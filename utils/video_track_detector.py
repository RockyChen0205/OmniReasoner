"""
Purpose: Inspect the video and audio tracks of media files.

Main logic:
- Use ffprobe to read stream and format information
- Classify media into video_only, audio_only, video_with_audio, etc.
- Support single files, batch files, and pre/post processing track comparison

Input:
- video_path: one or more media file paths
- --compare: original video and processed video paths
- --batch: text file with one video path per line

Output:
- stdout: media track summary or JSON comparison result
"""

import subprocess
import json
import os
from typing import Optional, Dict, Any, List


def get_video_streams_info(video_path: str) -> Optional[Dict[str, Any]]:
    """
    Get detailed information about all streams in a video file.

    Args:
        video_path: Path to the video file

    Returns:
        Dictionary containing stream information, or None if failed
    """
    if not os.path.exists(video_path):
        print(f"[ERROR] File does not exist: {video_path}")
        return None

    cmd = [
        "ffprobe",
        "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        video_path
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if result.returncode != 0:
            print(f"[ERROR] ffprobe failed: {result.stderr}")
            return None
        return json.loads(result.stdout)
    except subprocess.TimeoutExpired:
        print(f"[ERROR] ffprobe timeout for: {video_path}")
        return None
    except json.JSONDecodeError as e:
        print(f"[ERROR] Failed to parse ffprobe output: {e}")
        return None


def has_audio_stream(video_path: str) -> bool:
    """
    Check if video file has an audio stream.

    Args:
        video_path: Path to the video file

    Returns:
        True if audio stream exists, False otherwise
    """
    info = get_video_streams_info(video_path)
    if info is None:
        return False

    streams = info.get("streams", [])
    for stream in streams:
        if stream.get("codec_type") == "audio":
            return True
    return False


def has_video_stream(video_path: str) -> bool:
    """
    Check if video file has a video stream.

    Args:
        video_path: Path to the video file

    Returns:
        True if video stream exists, False otherwise
    """
    info = get_video_streams_info(video_path)
    if info is None:
        return False

    streams = info.get("streams", [])
    for stream in streams:
        if stream.get("codec_type") == "video":
            return True
    return False


def get_stream_summary(video_path: str) -> Dict[str, Any]:
    """
    Get a summary of video/audio streams.

    Args:
        video_path: Path to the video file

    Returns:
        Dictionary with stream information summary
    """
    info = get_video_streams_info(video_path)
    if info is None:
        return {"error": "Failed to get stream info"}

    summary = {
        "path": video_path,
        "exists": os.path.exists(video_path),
        "file_size": os.path.getsize(video_path) if os.path.exists(video_path) else 0,
        "has_video": False,
        "has_audio": False,
        "video_stream": None,
        "audio_stream": None,
        "duration": None,
        "format": None
    }

    streams = info.get("streams", [])
    format_info = info.get("format", {})

    summary["duration"] = float(format_info.get("duration", 0))
    summary["format"] = format_info.get("format_name", "unknown")

    for stream in streams:
        codec_type = stream.get("codec_type")
        if codec_type == "video":
            summary["has_video"] = True
            summary["video_stream"] = {
                "codec": stream.get("codec_name", "unknown"),
                "width": stream.get("width"),
                "height": stream.get("height"),
                "fps": stream.get("r_frame_rate", "unknown"),
                "bit_rate": stream.get("bit_rate", "unknown"),
            }
        elif codec_type == "audio":
            summary["has_audio"] = True
            summary["audio_stream"] = {
                "codec": stream.get("codec_name", "unknown"),
                "channels": stream.get("channels"),
                "sample_rate": stream.get("sample_rate", "unknown"),
                "bit_rate": stream.get("bit_rate", "unknown"),
            }

    return summary


def detect_media_type(video_path: str) -> str:
    """
    Detect the media type of a file.

    Args:
        video_path: Path to the video file

    Returns:
        One of: "video_with_audio", "video_only", "audio_only", "unknown", "not_found"
    """
    if not os.path.exists(video_path):
        return "not_found"

    summary = get_stream_summary(video_path)

    if "error" in summary:
        return "unknown"

    has_video = summary.get("has_video", False)
    has_audio = summary.get("has_audio", False)

    if has_video and has_audio:
        return "video_with_audio"
    elif has_video and not has_audio:
        return "video_only"
    elif has_audio and not has_video:
        return "audio_only"
    else:
        return "unknown"


def print_stream_info(video_path: str) -> None:
    """
    Print detailed stream information for a video file.

    Args:
        video_path: Path to the video file
    """
    summary = get_stream_summary(video_path)

    print(f"\n{'='*60}")
    print(f"Media Analysis: {video_path}")
    print(f"{'='*60}")

    if "error" in summary:
        print(f"Error: {summary['error']}")
        return

    print(f"File exists: {summary['exists']}")
    print(f"File size: {summary['file_size'] / 1024 / 1024:.2f} MB")
    print(f"Duration: {summary['duration']:.2f} seconds")
    print(f"Format: {summary['format']}")
    print(f"Media type: {detect_media_type(video_path)}")
    print("-" * 60)

    # Video stream info
    if summary["video_stream"]:
        vs = summary["video_stream"]
        print(f"[VIDEO] Codec: {vs['codec']}")
        print(f"        Resolution: {vs['width']}x{vs['height']}")
        print(f"        FPS: {vs['fps']}")
    else:
        print("[VIDEO] No video stream")

    # Audio stream info
    if summary["audio_stream"]:
        as_ = summary["audio_stream"]
        print(f"[AUDIO] Codec: {as_['codec']}")
        print(f"        Channels: {as_['channels']}")
        print(f"        Sample Rate: {as_['sample_rate']} Hz")
    else:
        print("[AUDIO] No audio stream")

    print(f"{'='*60}\n")


def compare_video_tracks(original_path: str, processed_path: str) -> Dict[str, Any]:
    """
    Compare video/audio tracks between original and processed video.

    Args:
        original_path: Path to the original video
        processed_path: Path to the processed video

    Returns:
        Comparison dictionary
    """
    original_summary = get_stream_summary(original_path)
    processed_summary = get_stream_summary(processed_path)

    comparison = {
        "original": original_summary,
        "processed": processed_summary,
        "changes": {
            "lost_video": original_summary.get("has_video") and not processed_summary.get("has_video"),
            "lost_audio": original_summary.get("has_audio") and not processed_summary.get("has_audio"),
            "gained_video": not original_summary.get("has_video") and processed_summary.get("has_video"),
            "gained_audio": not original_summary.get("has_audio") and processed_summary.get("has_audio"),
        }
    }

    return comparison


def batch_check(video_paths: List[str]) -> None:
    """
    Check multiple video files and print their media types.

    Args:
        video_paths: List of video file paths
    """
    print(f"\n{'='*60}")
    print(f"Batch Media Check: {len(video_paths)} files")
    print(f"{'='*60}\n")

    results = {}
    for path in video_paths:
        media_type = detect_media_type(path)
        results[path] = media_type
        print(f"[{'AUDIO_ONLY' if media_type == 'audio_only' else 'VIDEO_ONLY' if media_type == 'video_only' else 'VIDEO+AUDIO' if media_type == 'video_with_audio' else 'UNKNOWN'}] {path}")

    # Summary
    type_counts = {}
    for t in results.values():
        type_counts[t] = type_counts.get(t, 0) + 1

    print(f"\n{'-'*60}")
    print("Summary:")
    for t, count in type_counts.items():
        print(f"  {t}: {count}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python video_track_detector.py <video_path> [video_path2 ...]")
        print("       python video_track_detector.py --compare <original> <processed>")
        print("       python video_track_detector.py --batch <file_list.txt>")
        sys.exit(1)

    if sys.argv[1] == "--compare" and len(sys.argv) >= 4:
        comparison = compare_video_tracks(sys.argv[2], sys.argv[3])
        print("\nComparison Result:")
        print(json.dumps(comparison, indent=2, default=str))
    elif sys.argv[1] == "--batch" and len(sys.argv) >= 3:
        with open(sys.argv[2], 'r') as f:
            paths = [line.strip() for line in f if line.strip()]
        batch_check(paths)
    else:
        for path in sys.argv[1:]:
            print_stream_info(path)
