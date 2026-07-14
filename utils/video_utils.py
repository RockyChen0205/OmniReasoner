"""
Purpose: Provide reusable video probing, verification, and speed-up transcoding utilities.

Main logic:
- Use ffprobe to read video duration, audio track, video track, and file size
- Optionally use decord to verify video frame readability
- Use ffmpeg to generate speed-up videos that preserve both audio and video

Input:
- video_path: local video file path
- output_dir: output directory for speed-up videos

Output:
- VideoInfo: video metadata structure
- speed_video_path: path of the generated speed-up video
"""

import os
import json
import subprocess
from pathlib import Path
from typing import Optional, Tuple
from dataclasses import dataclass

@dataclass
class VideoInfo:
    """Information about a video file"""

    path: str
    duration: float
    has_video: bool
    has_audio: bool
    file_size: int
    is_valid: bool = True
    error: Optional[str] = None


def get_video_info_ffprobe(video_path: str) -> VideoInfo:
    """
    Get video information using ffprobe.

    Args:
        video_path: Path to the video file

    Returns:
        VideoInfo object with video details
    """
    if not os.path.exists(video_path):
        return VideoInfo(
            path=video_path,
            duration=0.0,
            has_video=False,
            has_audio=False,
            file_size=0,
            is_valid=False,
            error="File does not exist",
        )

    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        video_path,
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if result.returncode != 0:
            return VideoInfo(
                path=video_path,
                duration=0.0,
                has_video=False,
                has_audio=False,
                file_size=os.path.getsize(video_path),
                is_valid=False,
                error=f"ffprobe failed: {result.stderr[:200]}",
            )

        data = json.loads(result.stdout)
        format_info = data.get("format", {})
        streams = data.get("streams", [])

        duration = float(format_info.get("duration", 0))
        file_size = int(format_info.get("size", os.path.getsize(video_path)))

        has_video = False
        has_audio = False

        for stream in streams:
            codec_type = stream.get("codec_type")
            if codec_type == "video":
                has_video = True
            elif codec_type == "audio":
                has_audio = True

        return VideoInfo(
            path=video_path,
            duration=duration,
            has_video=has_video,
            has_audio=has_audio,
            file_size=file_size,
            is_valid=True,
        )

    except subprocess.TimeoutExpired:
        return VideoInfo(
            path=video_path,
            duration=0.0,
            has_video=False,
            has_audio=False,
            file_size=os.path.getsize(video_path),
            is_valid=False,
            error="ffprobe timeout",
        )
    except json.JSONDecodeError as e:
        return VideoInfo(
            path=video_path,
            duration=0.0,
            has_video=False,
            has_audio=False,
            file_size=os.path.getsize(video_path),
            is_valid=False,
            error=f"JSON parse error: {e}",
        )
    except Exception as e:
        return VideoInfo(
            path=video_path,
            duration=0.0,
            has_video=False,
            has_audio=False,
            file_size=os.path.getsize(video_path),
            is_valid=False,
            error=str(e)[:200],
        )


def verify_video_decord(
    video_path: str, min_frames: int = 4
) -> Tuple[bool, Optional[str]]:
    """
    Verify video using decord.

    Args:
        video_path: Path to the video file
        min_frames: Minimum number of frames required

    Returns:
        Tuple of (is_valid, error_message)
    """
    try:
        from decord import VideoReader, cpu

        vr = VideoReader(video_path, ctx=cpu(0))
        total_frames = len(vr)
        fps = vr.get_avg_fps()

        if total_frames < min_frames:
            return False, f"Too few frames ({total_frames} < {min_frames})"

        if fps <= 0:
            return False, f"Invalid fps ({fps})"

        # Try reading first and last frame
        _ = vr[0].asnumpy()
        _ = vr[min(total_frames - 1, 10)].asnumpy()

        del vr
        return True, None

    except ImportError:
        # Decord not available, skip this check
        return True, None
    except Exception as e:
        return False, str(e)[:200]


def verify_video_complete(
    video_path: str, min_frames: int = 4, require_audio: bool = False
) -> Tuple[bool, Optional[str]]:
    """
    Complete video verification including audio track check.

    Args:
        video_path: Path to the video file
        min_frames: Minimum number of frames required
        require_audio: Whether audio track is required

    Returns:
        Tuple of (is_valid, error_message)
    """
    # Check file exists
    if not os.path.exists(video_path):
        return False, "File does not exist"

    # Get video info
    info = get_video_info_ffprobe(video_path)
    if not info.is_valid:
        return False, info.error or "Unknown error"

    # Check file size
    if info.file_size < 1024:
        return False, f"File too small ({info.file_size} bytes)"

    # Check duration
    if info.duration <= 0:
        return False, "Invalid duration"

    # Check audio requirement
    if require_audio and not info.has_audio:
        return False, "Video must have audio track but none found"

    # Verify with decord
    is_valid, error = verify_video_decord(video_path, min_frames)
    if not is_valid:
        return False, error

    return True, None


def create_speed_video_ffmpeg(
    video_path: str,
    speed_factor: float,
    output_dir: str,
    video_start: float = 0.0,
    video_end: float = None,
) -> Optional[str]:
    """
    Create a speed-modified video using ffmpeg with strict audio+video speed.

    Args:
        video_path: Original video path
        speed_factor: Speed factor (e.g., 1.5 for 1.5x speed)
        output_dir: Output directory for speed video
        video_start: Start time in seconds
        video_end: End time in seconds (None for full video)

    Returns:
        Path to speed video, or None if failed (strict: must have both video and audio)
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    video_name = Path(video_path).stem
    speed_video_path = os.path.join(
        output_dir, f"{video_name}_speed_{speed_factor}x.mp4"
    )

    # Check if already exists and verify it has both video and audio
    if os.path.exists(speed_video_path):
        info = get_video_info_ffprobe(speed_video_path)
        if info.is_valid and info.has_video and info.has_audio:
            return speed_video_path

    # Build ffmpeg command - strict audio+video speed (no fallback)
    cmd = ["ffmpeg", "-y"]

    if video_start > 0:
        cmd.extend(["-ss", str(video_start)])

    cmd.extend(["-i", video_path])

    if video_end is not None:
        duration = video_end - video_start
        if duration > 0:
            cmd.extend(["-t", str(duration)])

    adjusted_speed = max(0.5, min(100.0, speed_factor))
    # Strict: must speed both video AND audio together
    filter_complex = (
        f"[0:v]setpts={1.0 / adjusted_speed}*PTS[v];[0:a]atempo={adjusted_speed}[a]"
    )

    cmd.extend(
        [
            "-filter_complex",
            filter_complex,
            "-map",
            "[v]",
            "-map",
            "[a]",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            "-preset",
            "fast",
            "-avoid_negative_ts",
            "1",
            speed_video_path,
        ]
    )

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        if result.returncode != 0:
            print(f"  FFmpeg error: {result.stderr[:300]}")
            return None

        # Verify the output has both video and audio
        if os.path.exists(speed_video_path):
            info = get_video_info_ffprobe(speed_video_path)
            if info.is_valid and info.has_video and info.has_audio:
                return speed_video_path
            else:
                print(
                    f"  Speed video missing video or audio: has_video={info.has_video}, has_audio={info.has_audio}"
                )
                # Clean up invalid file
                try:
                    os.remove(speed_video_path)
                except:
                    pass

        return None

    except Exception as e:
        print(f"  FFmpeg exception: {e}")
        return None
