#!/usr/bin/env python3
"""
Data Loader for Long Video Anomaly Dataset

This module provides data loaders for CG-Bench, AVQA, and LLaVA-Video-178K datasets.
"""

import json
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from pathlib import Path


@dataclass
class VideoEntry:
    """Video entry with metadata"""
    video_path: str
    video_id: str
    duration: Optional[float] = None  # in seconds
    metadata: Optional[Dict[str, Any]] = None


class CGBenchDataLoader:
    """Data loader for CG-Bench dataset"""

    def __init__(self, base_dir: str, json_file: str = "cgbench.json", video_subdir: str = "video"):
        """
        Initialize CG-Bench data loader

        Args:
            base_dir: Base directory of CG-Bench dataset
            json_file: Name of JSON file containing annotations
            video_subdir: Subdirectory containing videos
        """
        self.base_dir = Path(base_dir)
        self.json_file = self.base_dir / json_file
        self.video_dir = self.base_dir / video_subdir

    def load(self) -> List[VideoEntry]:
        """
        Load video entries from CG-Bench dataset

        Returns:
            List of VideoEntry objects
        """
        if not self.json_file.exists():
            raise FileNotFoundError(f"JSON file not found: {self.json_file}")

        with open(self.json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        entries = []
        seen_videos = set()

        for item in data:
            video_uid = item.get('video_uid', '')
            if not video_uid or video_uid in seen_videos:
                continue

            seen_videos.add(video_uid)

            # Try different video extensions
            video_path = None
            for ext in ['.mp4', '.avi', '.mov', '.mkv']:
                candidate = self.video_dir / f"{video_uid}{ext}"
                if candidate.exists():
                    video_path = str(candidate)
                    break

            if video_path is None:
                # Try without extension checking (just use .mp4)
                video_path = str(self.video_dir / f"{video_uid}.mp4")

            # Duration is in seconds in the JSON
            duration = item.get('duration', None)
            if duration is not None:
                duration = float(duration)

            entry = VideoEntry(
                video_path=video_path,
                video_id=video_uid,
                duration=duration,
                metadata={
                    'domain': item.get('domain', ''),
                    'sub_category': item.get('sub_category', ''),
                    'question': item.get('question', ''),
                    'answer': item.get('answer', ''),
                }
            )
            entries.append(entry)

        print(f"Loaded {len(entries)} unique videos from CG-Bench")
        return entries

    def filter_by_duration(self, entries: List[VideoEntry], 
                          min_duration: float = 0, 
                          max_duration: float = float('inf')) -> List[VideoEntry]:
        """
        Filter entries by duration

        Args:
            entries: List of video entries
            min_duration: Minimum duration in seconds
            max_duration: Maximum duration in seconds

        Returns:
            Filtered list of entries
        """
        filtered = []
        for entry in entries:
            if entry.duration is not None:
                if min_duration <= entry.duration <= max_duration:
                    filtered.append(entry)
            else:
                # Include entries without duration info
                filtered.append(entry)
        return filtered


class AVQADataLoader:
    """Data loader for AVQA dataset"""

    def __init__(self, base_dir: str, json_file: str = "train_r1aqa_line.json", video_subdir: str = "videos"):
        """
        Initialize AVQA data loader

        Args:
            base_dir: Base directory of AVQA dataset
            json_file: Name of JSON file containing annotations
            video_subdir: Subdirectory containing videos
        """
        self.base_dir = Path(base_dir)
        self.json_file = self.base_dir / json_file
        self.video_dir = self.base_dir / video_subdir

    def load(self) -> List[VideoEntry]:
        """
        Load video entries from AVQA dataset

        Returns:
            List of VideoEntry objects
        """
        if not self.json_file.exists():
            raise FileNotFoundError(f"JSON file not found: {self.json_file}")

        entries = []
        seen_videos = set()

        # AVQA uses JSONL format (one JSON per line)
        with open(self.json_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                item = json.loads(line)
                video_name = item.get('video_name', '')
                if not video_name or video_name in seen_videos:
                    continue

                seen_videos.add(video_name)

                # video_name + .mp4 is the video file name
                video_path = str(self.video_dir / f"{video_name}.mp4")

                entry = VideoEntry(
                    video_path=video_path,
                    video_id=video_name,
                    duration=None,  # Duration not provided in AVQA
                    metadata={
                        'video_id': item.get('video_id', ''),
                        'question_text': item.get('question_text', ''),
                        'question_type': item.get('question_type', ''),
                        'dataset_name': item.get('dataset_name', ''),
                    }
                )
                entries.append(entry)

        print(f"Loaded {len(entries)} unique videos from AVQA")
        return entries


class LLaVAVideo178KDataLoader:
    """Data loader for LLaVA-Video-178K dataset"""

    def __init__(self, base_dir: str, json_file: str = "llava_video_178k.json"):
        """
        Initialize LLaVA-Video-178K data loader

        Args:
            base_dir: Base directory of LLaVA-Video-178K dataset
            json_file: Name of JSON file containing annotations
        """
        self.base_dir = Path(base_dir)
        self.json_file = self.base_dir / json_file

    def load(self) -> List[VideoEntry]:
        """
        Load video entries from LLaVA-Video-178K dataset

        Returns:
            List of VideoEntry objects
        """
        if not self.json_file.exists():
            raise FileNotFoundError(f"JSON file not found: {self.json_file}")

        with open(self.json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        entries = []
        seen_videos = set()

        for item in data:
            video_rel_path = item.get('video', '')
            if not video_rel_path or video_rel_path in seen_videos:
                continue

            seen_videos.add(video_rel_path)

            # video field contains relative path from base_dir
            video_path = str(self.base_dir / video_rel_path)

            # Duration is provided in seconds
            duration = item.get('duration', None)
            if duration is not None:
                duration = float(duration)

            entry = VideoEntry(
                video_path=video_path,
                video_id=item.get('id', ''),
                duration=duration,
                metadata={
                    'data_source': item.get('data_source', ''),
                    'video_rel_path': video_rel_path,
                }
            )
            entries.append(entry)

        print(f"Loaded {len(entries)} unique videos from LLaVA-Video-178K")
        return entries

    def filter_by_duration(self, entries: List[VideoEntry], 
                          min_duration: float = 0, 
                          max_duration: float = float('inf')) -> List[VideoEntry]:
        """
        Filter entries by duration

        Args:
            entries: List of video entries
            min_duration: Minimum duration in seconds
            max_duration: Maximum duration in seconds

        Returns:
            Filtered list of entries
        """
        filtered = []
        for entry in entries:
            if entry.duration is not None:
                if min_duration <= entry.duration <= max_duration:
                    filtered.append(entry)
            else:
                # Include entries without duration info
                filtered.append(entry)
        return filtered


def get_valid_video_paths(entries: List[VideoEntry], check_exists: bool = True) -> List[str]:
    """
    Get list of valid video paths from entries

    Args:
        entries: List of video entries
        check_exists: Whether to check if files exist

    Returns:
        List of valid video paths
    """
    paths = []
    for entry in entries:
        if check_exists:
            if Path(entry.video_path).exists():
                paths.append(entry.video_path)
        else:
            paths.append(entry.video_path)
    return paths


def load_cgbench_videos(base_dir: str, 
                       json_file: str = "cgbench.json",
                       video_subdir: str = "video",
                       min_duration: float = 0,
                       max_duration: float = float('inf'),
                       check_exists: bool = True) -> List[str]:
    """
    Convenience function to load CG-Bench videos

    Args:
        base_dir: Base directory of CG-Bench dataset
        json_file: Name of JSON file
        video_subdir: Subdirectory containing videos
        min_duration: Minimum duration filter (seconds)
        max_duration: Maximum duration filter (seconds)
        check_exists: Whether to check if files exist

    Returns:
        List of video paths
    """
    loader = CGBenchDataLoader(base_dir, json_file, video_subdir)
    entries = loader.load()

    if min_duration > 0 or max_duration < float('inf'):
        entries = loader.filter_by_duration(entries, min_duration, max_duration)

    return get_valid_video_paths(entries, check_exists)


def load_avqa_videos(base_dir: str,
                    json_file: str = "train_r1aqa_line.json",
                    video_subdir: str = "videos",
                    check_exists: bool = True) -> List[str]:
    """
    Convenience function to load AVQA videos

    Args:
        base_dir: Base directory of AVQA dataset
        json_file: Name of JSON file
        video_subdir: Subdirectory containing videos
        check_exists: Whether to check if files exist

    Returns:
        List of video paths
    """
    loader = AVQADataLoader(base_dir, json_file, video_subdir)
    entries = loader.load()
    return get_valid_video_paths(entries, check_exists)


def load_llavavideo178k_videos_with_duration(base_dir: str,
                                             json_file: str = "llava_video_178k.json",
                                             min_duration: float = 0,
                                             max_duration: float = float('inf'),
                                             check_exists: bool = True) -> Tuple[List[str], Dict[str, float]]:
    """
    Load LLaVA-Video-178K videos with pre-loaded duration info from JSON.
    
    Args:
        base_dir: Base directory of LLaVA-Video-178K dataset
        json_file: Name of JSON file
        min_duration: Minimum duration filter (seconds)
        max_duration: Maximum duration filter (seconds)
        check_exists: Whether to check if files exist
        
    Returns:
        Tuple of (list of video paths, dict of video_path -> duration)
    """
    loader = LLaVAVideo178KDataLoader(base_dir, json_file)
    entries = loader.load()
    
    if min_duration > 0 or max_duration < float('inf'):
        entries = loader.filter_by_duration(entries, min_duration, max_duration)
    
    video_paths = []
    duration_map = {}
    
    for entry in entries:
        if check_exists and not Path(entry.video_path).exists():
            continue
        video_paths.append(entry.video_path)
        if entry.duration is not None:
            duration_map[entry.video_path] = entry.duration
    
    print(f"Loaded {len(video_paths)} videos with {len(duration_map)} duration entries")
    return video_paths, duration_map


def load_llavavideo178k_videos(base_dir: str,
                               json_file: str = "llava_video_178k.json",
                               min_duration: float = 0,
                               max_duration: float = float('inf'),
                               check_exists: bool = True) -> List[str]:
    """
    Convenience function to load LLaVA-Video-178K videos

    Args:
        base_dir: Base directory of LLaVA-Video-178K dataset
        json_file: Name of JSON file
        min_duration: Minimum duration filter (seconds)
        max_duration: Maximum duration filter (seconds)
        check_exists: Whether to check if files exist

    Returns:
        List of video paths
    """
    loader = LLaVAVideo178KDataLoader(base_dir, json_file)
    entries = loader.load()

    if min_duration > 0 or max_duration < float('inf'):
        entries = loader.filter_by_duration(entries, min_duration, max_duration)

    return get_valid_video_paths(entries, check_exists)


if __name__ == "__main__":
    # Test loading
    print("Testing CG-Bench loader...")
    cgbench_dir = "/path/to/CG-Bench"
    try:
        cgbench_videos = load_cgbench_videos(cgbench_dir, check_exists=False)
        print(f"CG-Bench: Found {len(cgbench_videos)} video paths")
        if cgbench_videos:
            print(f"Example: {cgbench_videos[0]}")
    except Exception as e:
        print(f"Error loading CG-Bench: {e}")

    print("\nTesting AVQA loader...")
    avqa_dir = "/path/to/AVQA_dataset"
    try:
        avqa_videos = load_avqa_videos(avqa_dir, check_exists=False)
        print(f"AVQA: Found {len(avqa_videos)} video paths")
        if avqa_videos:
            print(f"Example: {avqa_videos[0]}")
    except Exception as e:
        print(f"Error loading AVQA: {e}")

    print("\nTesting LLaVA-Video-178K loader...")
    llava_dir = "/path/to/LLaVA-Video-178K"
    try:
        llava_videos = load_llavavideo178k_videos(llava_dir, check_exists=False)
        print(f"LLaVA-Video-178K: Found {len(llava_videos)} video paths")
        if llava_videos:
            print(f"Example: {llava_videos[0]}")
    except Exception as e:
        print(f"Error loading LLaVA-Video-178K: {e}")
