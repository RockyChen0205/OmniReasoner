#!/usr/bin/env python3
"""
Filter out already-used segments from FineVideo source data.

This script reads:
1. The original FineVideo metadata JSON (source)
2. The previously generated multi-segment composition dataset JSON
3. Outputs a new JSON containing only unused segments

Usage:
    python filter_used_segments.py \
        --source_metadata /path/to/finevideo_metadata.json \
        --used_dataset /path/to/long_video_dataset.json \
        --output /path/to/remaining_metadata.json
"""

import json
import argparse
from typing import Set, List, Dict, Any
from collections import defaultdict


def load_source_metadata(source_path: str) -> List[Dict[str, Any]]:
    """Load source FineVideo metadata"""
    with open(source_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_used_dataset(used_dataset_path: str) -> List[Dict[str, Any]]:
    """Load previously generated multi-segment composition dataset"""
    with open(used_dataset_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def extract_used_video_ids(used_dataset: List[Dict[str, Any]]) -> Set[str]:
    """
    Extract all video IDs that have been used in the multi-segment dataset.

    Returns a set of video IDs (without extension) that were used.
    """
    used_ids: Set[str] = set()

    for sample in used_dataset:
        for segment in sample.get('segments', []):
            video_id = segment.get('video_id', '')
            if video_id:
                # Remove extension if present
                if video_id.endswith('.mp4'):
                    video_id = video_id[:-4]
                used_ids.add(video_id)

    return used_ids


def extract_used_by_original_filename(used_dataset: List[Dict[str, Any]]) -> Set[str]:
    """
    Extract video IDs by original_json_filename field.
    This handles the case where video_id might differ from original filename.
    """
    used_ids: Set[str] = set()

    for sample in used_dataset:
        for segment in sample.get('segments', []):
            metadata = segment.get('metadata', {})

            # Try original_json_filename first
            original_json = metadata.get('original_json_filename', '')
            if original_json:
                video_id = original_json.replace('.json', '')
                used_ids.add(video_id)

            # Also try video_id field
            video_id = segment.get('video_id', '')
            if video_id:
                if video_id.endswith('.mp4'):
                    video_id = video_id[:-4]
                used_ids.add(video_id)

    return used_ids


def filter_source_data(
    source_data: List[Dict[str, Any]],
    used_ids: Set[str]
) -> List[Dict[str, Any]]:
    """
    Filter out segments whose video_id is in used_ids.

    We also track which source entries should be kept.
    """
    remaining: List[Dict[str, Any]] = []
    removed_count = 0
    kept_count = 0

    for entry in source_data:
        # Get video identifier from entry
        video_id = entry.get('original_json_filename', '').replace('.json', '')
        if not video_id:
            video_filename = entry.get('_video_filename', '')
            video_id = video_filename.replace('.mp4', '')

        if video_id in used_ids:
            removed_count += 1
        else:
            remaining.append(entry)
            kept_count += 1

    print(f"Removed: {removed_count}, Kept: {kept_count}")
    return remaining


def print_statistics(source_data: List[Dict[str, Any]], used_ids: Set[str]):
    """Print statistics about the filtering"""
    # Count by duration category
    short = 0    # < 5 min
    medium = 0   # 5-10 min
    long = 0     # > 10 min

    for entry in source_data:
        video_id = entry.get('original_json_filename', '').replace('.json', '')
        if video_id in used_ids:
            continue

        duration = entry.get('duration_seconds', 0)
        if duration < 300:
            short += 1
        elif duration <= 600:
            medium += 1
        else:
            long += 1

    print(f"\n=== Remaining Data Statistics ===")
    print(f"Total remaining entries: {len(source_data) - len(used_ids)}")
    print(f"  Short videos (<5min): {short}")
    print(f"  Medium videos (5-10min): {medium}")
    print(f"  Long videos (>10min): {long}")


def main():
    parser = argparse.ArgumentParser(
        description='Filter out used segments from FineVideo source data'
    )
    parser.add_argument(
        '--source_metadata',
        type=str,
        required=True,
        help='Path to source FineVideo metadata JSON'
    )
    parser.add_argument(
        '--used_dataset',
        type=str,
        required=True,
        help='Path to previously generated multi-segment composition dataset JSON'
    )
    parser.add_argument(
        '--output',
        type=str,
        required=True,
        help='Path to output JSON with remaining segments'
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Print detailed statistics'
    )

    args = parser.parse_args()

    print(f"Loading source metadata: {args.source_metadata}")
    source_data = load_source_metadata(args.source_metadata)
    print(f"Loaded {len(source_data)} source entries")

    print(f"\nLoading used dataset: {args.used_dataset}")
    used_dataset = load_used_dataset(args.used_dataset)
    print(f"Loaded {len(used_dataset)} previously generated samples")

    # Extract used video IDs
    print("\nExtracting used video IDs...")
    used_ids_by_segments = extract_used_video_ids(used_dataset)
    used_ids_by_filename = extract_used_by_original_filename(used_dataset)

    # Combine both sets to be comprehensive
    all_used_ids = used_ids_by_segments | used_ids_by_filename
    print(f"Found {len(all_used_ids)} unique used video IDs")

    if args.verbose:
        print("\nSample of used IDs:")
        for vid in list(all_used_ids)[:10]:
            print(f"  - {vid}")

    # Filter source data
    print("\nFiltering source data...")
    remaining = filter_source_data(source_data, all_used_ids)

    if args.verbose:
        print_statistics(remaining, all_used_ids)

    # Save remaining data
    print(f"\nSaving remaining {len(remaining)} entries to: {args.output}")
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(remaining, f, ensure_ascii=False, indent=2)

    print("Done!")


if __name__ == "__main__":
    main()
