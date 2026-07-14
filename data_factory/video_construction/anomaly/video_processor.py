#!/usr/bin/env python3
"""
Video Processing Utilities for Long Video Anomaly Insertion

This module provides utilities for video processing including:
- Video duration detection
- Video segment extraction
- Audio/video manipulation
- Anomaly insertion
"""

import subprocess
import json
import os
import tempfile
import uuid
from typing import Optional
from dataclasses import dataclass
from pathlib import Path


@dataclass
class VideoInfo:
    """Video metadata information"""

    duration: float  # in seconds
    width: int
    height: int
    fps: float
    has_audio: bool


@dataclass
class AnomalySegment:
    """Anomaly segment information"""

    start_time: float  # start time in seconds
    end_time: float  # end time in seconds
    anomaly_type: str  # 'audio_only', 'video_only', 'both'
    source_video: str  # path to source video for anomaly
    description: str  # description of the anomaly


class VideoProcessor:
    """Video processing utilities for anomaly insertion"""

    def __init__(self, ffmpeg_path: str = "ffmpeg", temp_dir_base: str = None):
        """
        Initialize video processor

        Args:
            ffmpeg_path: Path to ffmpeg executable
            temp_dir_base: Base directory for temporary files (default: system temp)
        """
        self.ffmpeg_path = ffmpeg_path
        self.temp_dir_base = temp_dir_base

        # Default standardization settings
        self.target_fps = 30
        self.target_width = 1280
        self.target_height = 720
        self.target_audio_rate = 44100
        self.video_codec = "libopenh264"  # Will fallback if not available
        self.audio_codec = "aac"
        self.video_bitrate = "2M"
        self.audio_bitrate = "128k"

    def _create_unique_temp_dir(self) -> Path:
        """
        Create a unique temporary directory for this operation.
        This ensures multiple processes don't interfere with each other.

        Returns:
            Path to the unique temporary directory
        """
        if self.temp_dir_base:
            base = Path(self.temp_dir_base)
            base.mkdir(parents=True, exist_ok=True)
            # Create unique subdirectory with UUID
            unique_dir = base / f"temp_{uuid.uuid4().hex[:12]}_{os.getpid()}"
        else:
            # Use system temp directory
            unique_dir = Path(tempfile.mkdtemp(prefix="video_anomaly_"))

        unique_dir.mkdir(parents=True, exist_ok=True)
        return unique_dir

    def _cleanup_temp_dir(self, temp_dir: Path) -> None:
        """
        Safely clean up a temporary directory and all its contents.

        Args:
            temp_dir: Path to the temporary directory to clean up
        """
        if temp_dir and temp_dir.exists():
            try:
                for temp_file in temp_dir.glob("*"):
                    try:
                        temp_file.unlink()
                    except OSError:
                        pass
                temp_dir.rmdir()
            except OSError:
                pass

    def normalize_video_segment(
        self,
        input_path: str,
        output_path: str,
        start_time: float,
        duration: float,
        target_width: int = None,
        target_height: int = None,
        target_fps: float = None,
    ) -> bool:
        """
        Extract and normalize a video segment to standard format.
        This ensures all segments have consistent encoding for seamless concatenation.

        Args:
            input_path: Input video path
            output_path: Output video path
            start_time: Start time in seconds
            duration: Duration in seconds
            target_width: Target width (default: use instance setting)
            target_height: Target height (default: use instance setting)
            target_fps: Target fps (default: use instance setting)

        Returns:
            True if successful, False otherwise
        """
        try:
            width = target_width or self.target_width
            height = target_height or self.target_height
            fps = target_fps or self.target_fps

            # Build filter for scaling with padding to maintain aspect ratio
            vf_filter = f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,fps={fps}"

            cmd = [
                self.ffmpeg_path,
                "-ss",
                str(start_time),  # Seek before input for faster processing
                "-i",
                input_path,
                "-t",
                str(duration),
                "-vf",
                vf_filter,
                "-c:v",
                self.video_codec,
                "-b:v",
                self.video_bitrate,
                "-preset",
                "fast",
                "-c:a",
                self.audio_codec,
                "-ar",
                str(self.target_audio_rate),
                "-b:a",
                self.audio_bitrate,
                "-ac",
                "2",  # Stereo audio
                "-map",
                "0:v:0",
                "-map",
                "0:a:0?",  # Optional audio
                "-y",
                output_path,
            ]

            result = subprocess.run(cmd, capture_output=True, text=True)

            if result.returncode != 0:
                # Try without preset (for libopenh264)
                cmd_fallback = [
                    self.ffmpeg_path,
                    "-ss",
                    str(start_time),
                    "-i",
                    input_path,
                    "-t",
                    str(duration),
                    "-vf",
                    vf_filter,
                    "-c:a",
                    self.audio_codec,
                    "-ar",
                    str(self.target_audio_rate),
                    "-b:a",
                    self.audio_bitrate,
                    "-ac",
                    "2",
                    "-map",
                    "0:v:0",
                    "-map",
                    "0:a:0?",
                    "-y",
                    output_path,
                ]
                result = subprocess.run(cmd_fallback, capture_output=True, text=True)

            return result.returncode == 0

        except Exception as e:
            print(f"Error normalizing video segment: {e}")
            return False

    def normalize_audio_segment(
        self, input_path: str, output_path: str, start_time: float, duration: float
    ) -> bool:
        """
        Extract and normalize an audio segment to standard format.

        Args:
            input_path: Input video/audio path
            output_path: Output audio path
            start_time: Start time in seconds
            duration: Duration in seconds

        Returns:
            True if successful, False otherwise
        """
        try:
            cmd = [
                self.ffmpeg_path,
                "-ss",
                str(start_time),
                "-i",
                input_path,
                "-t",
                str(duration),
                "-vn",  # No video
                "-c:a",
                self.audio_codec,
                "-ar",
                str(self.target_audio_rate),
                "-b:a",
                self.audio_bitrate,
                "-ac",
                "2",
                "-y",
                output_path,
            ]

            result = subprocess.run(cmd, capture_output=True, text=True)
            return result.returncode == 0

        except Exception as e:
            print(f"Error normalizing audio segment: {e}")
            return False

    def get_video_info(self, video_path: str) -> VideoInfo:
        """
        Get video metadata using ffprobe

        Args:
            video_path: Path to video file

        Returns:
            VideoInfo object with video metadata
        """
        try:
            # Run ffprobe to get video information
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

            result = subprocess.run(cmd, capture_output=True, text=True)

            if result.returncode != 0:
                raise Exception(f"FFprobe failed: {result.stderr}")

            info = json.loads(result.stdout)

            # Extract video stream info
            video_stream = None
            audio_stream = None

            for stream in info["streams"]:
                if stream["codec_type"] == "video":
                    video_stream = stream
                elif stream["codec_type"] == "audio":
                    audio_stream = stream

            if not video_stream:
                raise Exception("No video stream found")

            duration = float(info["format"]["duration"])
            width = int(video_stream["width"])
            height = int(video_stream["height"])
            fps_str = video_stream.get("r_frame_rate", "0/1")
            fps = eval(fps_str) if "/" in fps_str else float(fps_str)
            has_audio = audio_stream is not None

            return VideoInfo(
                duration=duration,
                width=width,
                height=height,
                fps=fps,
                has_audio=has_audio,
            )

        except Exception as e:
            raise Exception(f"Failed to get video info for {video_path}: {e}")

    def extract_video_segment(
        self, input_path: str, output_path: str, start_time: float, duration: float
    ) -> bool:
        """
        Extract a segment from video

        Args:
            input_path: Input video path
            output_path: Output video path
            start_time: Start time in seconds
            duration: Duration in seconds

        Returns:
            True if successful, False otherwise
        """
        try:
            cmd = [
                self.ffmpeg_path,
                "-i",
                input_path,
                "-ss",
                str(start_time),
                "-t",
                str(duration),
                "-c",
                "copy",  # Copy without re-encoding
                "-y",  # Overwrite output
                output_path,
            ]

            result = subprocess.run(cmd, capture_output=True, text=True)
            return result.returncode == 0

        except Exception as e:
            print(f"Error extracting video segment: {e}")
            return False

    def extract_audio_segment(
        self, input_path: str, output_path: str, start_time: float, duration: float
    ) -> bool:
        """
        Extract audio segment from video

        Args:
            input_path: Input video path
            output_path: Output audio path
            start_time: Start time in seconds
            duration: Duration in seconds

        Returns:
            True if successful, False otherwise
        """
        try:
            cmd = [
                self.ffmpeg_path,
                "-i",
                input_path,
                "-ss",
                str(start_time),
                "-t",
                str(duration),
                "-vn",  # No video
                "-acodec",
                "copy",
                "-y",
                output_path,
            ]

            result = subprocess.run(cmd, capture_output=True, text=True)
            return result.returncode == 0

        except Exception as e:
            print(f"Error extracting audio segment: {e}")
            return False

    def replace_both_segment(
        self,
        main_video: str,
        anomaly_video: str,
        output_path: str,
        start_time: float,
        duration: float,
    ) -> bool:
        """
        Replace both audio and video in a segment of main video with anomaly content.
        The total duration of the output video remains the same as the main video.

        Args:
            main_video: Path to main video
            anomaly_video: Path to anomaly video
            output_path: Output video path
            start_time: Start time for replacement (in main video)
            duration: Duration of replacement

        Returns:
            True if successful, False otherwise
        """
        temp_dir = None
        try:
            temp_dir = self._create_unique_temp_dir()

            main_info = self.get_video_info(main_video)
            end_time = min(start_time + duration, main_info.duration)
            actual_duration = end_time - start_time

            print(
                f"  Replacing both audio and video [{start_time:.1f}s - {end_time:.1f}s]..."
            )

            # Prepare normalized anomaly segment matching main video specs
            anomaly_normalized = temp_dir / "anomaly_both_normalized.mp4"
            if not self.normalize_video_segment(
                anomaly_video,
                str(anomaly_normalized),
                0,
                actual_duration,
                main_info.width,
                main_info.height,
                main_info.fps,
            ):
                print("  Failed to normalize anomaly segment")
                self._cleanup_temp_dir(temp_dir)
                return False

            # Use filter_complex to overlay anomaly on main video at specific time
            # This keeps total duration unchanged
            filter_complex = (
                f"[0:v]trim=0:{start_time},setpts=PTS-STARTPTS[v0];"
                f"[0:v]trim={end_time},setpts=PTS-STARTPTS[v2];"
                f"[1:v]setpts=PTS-STARTPTS[v1];"
                f"[v0][v1][v2]concat=n=3:v=1:a=0[vout];"
                f"[0:a]atrim=0:{start_time},asetpts=PTS-STARTPTS[a0];"
                f"[0:a]atrim={end_time},asetpts=PTS-STARTPTS[a2];"
                f"[1:a]asetpts=PTS-STARTPTS[a1];"
                f"[a0][a1][a2]concat=n=3:v=0:a=1[aout]"
            )

            cmd = [
                self.ffmpeg_path,
                "-i",
                main_video,
                "-i",
                str(anomaly_normalized),
                "-filter_complex",
                filter_complex,
                "-map",
                "[vout]",
                "-map",
                "[aout]",
                "-c:v",
                self.video_codec,
                "-b:v",
                self.video_bitrate,
                "-c:a",
                self.audio_codec,
                "-b:a",
                self.audio_bitrate,
                "-y",
                output_path,
            ]

            result = subprocess.run(cmd, capture_output=True, text=True)

            # Cleanup
            self._cleanup_temp_dir(temp_dir)

            if result.returncode != 0:
                print(f"  Replacement failed: {result.stderr}")
                # Try fallback method
                return self._replace_both_fallback(
                    main_video,
                    anomaly_video,
                    output_path,
                    start_time,
                    actual_duration,
                    main_info,
                )

            return True

        except Exception as e:
            print(f"Error replacing both segment: {e}")
            if temp_dir:
                self._cleanup_temp_dir(temp_dir)
            return False

    def _replace_both_fallback(
        self,
        main_video: str,
        anomaly_video: str,
        output_path: str,
        start_time: float,
        duration: float,
        main_info,
    ) -> bool:
        """Fallback method using concatenation for replacing both audio and video."""
        temp_dir = None
        try:
            temp_dir = self._create_unique_temp_dir()

            end_time = start_time + duration

            # Normalize all segments
            part1 = temp_dir / "part1_both.mp4"
            anomaly_norm = temp_dir / "anomaly_both.mp4"
            part2 = temp_dir / "part2_both.mp4"

            success = True
            if start_time > 0:
                success = self.normalize_video_segment(
                    main_video,
                    str(part1),
                    0,
                    start_time,
                    main_info.width,
                    main_info.height,
                    main_info.fps,
                )

            if success:
                success = self.normalize_video_segment(
                    anomaly_video,
                    str(anomaly_norm),
                    0,
                    duration,
                    main_info.width,
                    main_info.height,
                    main_info.fps,
                )

            if success and end_time < main_info.duration:
                success = self.normalize_video_segment(
                    main_video,
                    str(part2),
                    end_time,
                    main_info.duration - end_time,
                    main_info.width,
                    main_info.height,
                    main_info.fps,
                )

            if not success:
                self._cleanup_temp_dir(temp_dir)
                return False

            # Concatenate
            concat_file = temp_dir / "concat_both.txt"
            with open(concat_file, "w") as f:
                if start_time > 0 and part1.exists():
                    f.write(f"file '{part1.absolute()}'\n")
                f.write(f"file '{anomaly_norm.absolute()}'\n")
                if end_time < main_info.duration and part2.exists():
                    f.write(f"file '{part2.absolute()}'\n")

            cmd = [
                self.ffmpeg_path,
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_file),
                "-c",
                "copy",
                "-y",
                output_path,
            ]

            result = subprocess.run(cmd, capture_output=True, text=True)

            # Cleanup
            self._cleanup_temp_dir(temp_dir)

            return result.returncode == 0

        except Exception as e:
            print(f"Fallback method failed: {e}")
            if temp_dir:
                self._cleanup_temp_dir(temp_dir)
            return False

    def replace_video_only_segment(
        self,
        main_video: str,
        anomaly_video: str,
        output_path: str,
        start_time: float,
        duration: float,
    ) -> bool:
        """
        Replace video frames only in a segment, keeping original audio from main video.
        The total duration remains the same - anomaly video frames OVERLAY the main video.

        Args:
            main_video: Path to main video
            anomaly_video: Path to anomaly video (for video frames only)
            output_path: Output video path
            start_time: Start time for replacement (in main video)
            duration: Duration of replacement

        Returns:
            True if successful, False otherwise
        """
        temp_dir = None
        try:
            temp_dir = self._create_unique_temp_dir()

            main_info = self.get_video_info(main_video)
            end_time = min(start_time + duration, main_info.duration)
            actual_duration = end_time - start_time

            print(
                f"  Replacing video frames only [{start_time:.1f}s - {end_time:.1f}s], keeping original audio..."
            )

            # Prepare normalized anomaly video (video only) matching main video specs
            anomaly_normalized = temp_dir / "anomaly_video_only_normalized.mp4"
            vf_filter = f"scale={main_info.width}:{main_info.height}:force_original_aspect_ratio=decrease,pad={main_info.width}:{main_info.height}:(ow-iw)/2:(oh-ih)/2,fps={main_info.fps}"

            cmd_normalize = [
                self.ffmpeg_path,
                "-i",
                anomaly_video,
                "-t",
                str(actual_duration),
                "-vf",
                vf_filter,
                "-an",  # No audio from anomaly
                "-c:v",
                self.video_codec,
                "-b:v",
                self.video_bitrate,
                "-y",
                str(anomaly_normalized),
            ]
            result = subprocess.run(cmd_normalize, capture_output=True, text=True)
            if result.returncode != 0:
                # Fallback without specific codec
                cmd_normalize = [
                    self.ffmpeg_path,
                    "-i",
                    anomaly_video,
                    "-t",
                    str(actual_duration),
                    "-vf",
                    vf_filter,
                    "-an",
                    "-y",
                    str(anomaly_normalized),
                ]
                result = subprocess.run(cmd_normalize, capture_output=True, text=True)
                if result.returncode != 0:
                    print(f"  Failed to normalize anomaly video: {result.stderr}")
                    self._cleanup_temp_dir(temp_dir)
                    return False

            # Use filter_complex to replace video frames while keeping original audio
            # Video: concat segments [0:start] + [anomaly] + [start+dur:end]
            # Audio: keep original unchanged
            filter_complex = (
                f"[0:v]trim=0:{start_time},setpts=PTS-STARTPTS[v0];"
                f"[0:v]trim={end_time},setpts=PTS-STARTPTS[v2];"
                f"[1:v]setpts=PTS-STARTPTS[v1];"
                f"[v0][v1][v2]concat=n=3:v=1:a=0[vout]"
            )

            cmd = [
                self.ffmpeg_path,
                "-i",
                main_video,
                "-i",
                str(anomaly_normalized),
                "-filter_complex",
                filter_complex,
                "-map",
                "[vout]",
                "-map",
                "0:a",  # Keep original audio from main video
                "-c:v",
                self.video_codec,
                "-b:v",
                self.video_bitrate,
                "-c:a",
                self.audio_codec,
                "-b:a",
                self.audio_bitrate,
                "-y",
                output_path,
            ]
            result = subprocess.run(cmd, capture_output=True, text=True)

            # Cleanup
            self._cleanup_temp_dir(temp_dir)

            if result.returncode != 0:
                print(f"Error combining video with audio: {result.stderr}")
                return False

            return True

        except Exception as e:
            print(f"Error replacing video only segment: {e}")
            if temp_dir:
                self._cleanup_temp_dir(temp_dir)
            return False

    def replace_audio_segment(
        self,
        main_video: str,
        anomaly_audio: str,
        output_path: str,
        start_time: float,
        duration: float,
    ) -> bool:
        """
        Replace audio only in a segment of main video with anomaly audio.
        Video frames remain unchanged. Total duration stays the same.

        Args:
            main_video: Path to main video
            anomaly_audio: Path to anomaly audio/video source
            output_path: Output video path
            start_time: Start time for replacement (in main video)
            duration: Duration of replacement

        Returns:
            True if successful, False otherwise
        """
        temp_dir = None
        try:
            temp_dir = self._create_unique_temp_dir()

            main_info = self.get_video_info(main_video)
            end_time = min(start_time + duration, main_info.duration)
            actual_duration = end_time - start_time

            print(
                f"  Replacing audio only [{start_time:.1f}s - {end_time:.1f}s], keeping original video..."
            )

            # Normalize anomaly audio
            anomaly_audio_normalized = temp_dir / "anomaly_audio_normalized.aac"
            if not self.normalize_audio_segment(
                anomaly_audio, str(anomaly_audio_normalized), 0, actual_duration
            ):
                print("  Failed to normalize anomaly audio")
                self._cleanup_temp_dir(temp_dir)
                return False

            # Use filter_complex to replace audio while keeping original video
            # Video: keep original unchanged
            # Audio: concat segments [0:start] + [anomaly] + [start+dur:end]
            filter_complex = (
                f"[0:a]atrim=0:{start_time},asetpts=PTS-STARTPTS[a0];"
                f"[0:a]atrim={end_time},asetpts=PTS-STARTPTS[a2];"
                f"[1:a]asetpts=PTS-STARTPTS[a1];"
                f"[a0][a1][a2]concat=n=3:v=0:a=1[aout]"
            )

            cmd = [
                self.ffmpeg_path,
                "-i",
                main_video,
                "-i",
                str(anomaly_audio_normalized),
                "-filter_complex",
                filter_complex,
                "-map",
                "0:v",  # Keep original video
                "-map",
                "[aout]",
                "-c:v",
                "copy",  # Copy video without re-encoding
                "-c:a",
                self.audio_codec,
                "-b:a",
                self.audio_bitrate,
                "-y",
                output_path,
            ]

            result = subprocess.run(cmd, capture_output=True, text=True)

            # Cleanup
            self._cleanup_temp_dir(temp_dir)

            if result.returncode != 0:
                print(f"  Audio replacement failed: {result.stderr}")
                # Try fallback method
                return self._replace_audio_fallback(
                    main_video,
                    anomaly_audio,
                    output_path,
                    start_time,
                    actual_duration,
                    main_info,
                )

            return True

        except Exception as e:
            print(f"Error replacing audio segment: {e}")
            if temp_dir:
                self._cleanup_temp_dir(temp_dir)
            return False

    def _replace_audio_fallback(
        self,
        main_video: str,
        anomaly_audio: str,
        output_path: str,
        start_time: float,
        duration: float,
        main_info,
    ) -> bool:
        """Fallback method for audio replacement using concatenation."""
        temp_dir = None
        try:
            temp_dir = self._create_unique_temp_dir()

            end_time = start_time + duration

            # Normalize all audio segments
            part1_audio = temp_dir / "part1_audio_normalized.aac"
            anomaly_audio_normalized = temp_dir / "anomaly_audio_normalized.aac"
            part2_audio = temp_dir / "part2_audio_normalized.aac"

            # Extract and normalize audio before anomaly
            if start_time > 0:
                if not self.normalize_audio_segment(
                    main_video, str(part1_audio), 0, start_time
                ):
                    self._cleanup_temp_dir(temp_dir)
                    return False

            # Extract and normalize anomaly audio
            if not self.normalize_audio_segment(
                anomaly_audio, str(anomaly_audio_normalized), 0, duration
            ):
                self._cleanup_temp_dir(temp_dir)
                return False

            # Extract and normalize audio after anomaly
            if end_time < main_info.duration:
                remaining_duration = main_info.duration - end_time
                if not self.normalize_audio_segment(
                    main_video, str(part2_audio), end_time, remaining_duration
                ):
                    self._cleanup_temp_dir(temp_dir)
                    return False

            # Concatenate normalized audio
            concat_file = temp_dir / "audio_concat.txt"
            with open(concat_file, "w") as f:
                if start_time > 0 and part1_audio.exists():
                    f.write(f"file '{part1_audio.absolute()}'\n")
                f.write(f"file '{anomaly_audio_normalized.absolute()}'\n")
                if end_time < main_info.duration and part2_audio.exists():
                    f.write(f"file '{part2_audio.absolute()}'\n")

            modified_audio = temp_dir / "modified_audio.aac"
            print("  Concatenating normalized audio segments...")
            cmd_concat = [
                self.ffmpeg_path,
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_file),
                "-c",
                "copy",  # Safe now since all are normalized
                "-y",
                str(modified_audio),
            ]

            result = subprocess.run(cmd_concat, capture_output=True, text=True)
            if result.returncode != 0:
                print(f"  Audio concatenation failed: {result.stderr}")
                self._cleanup_temp_dir(temp_dir)
                return False

            # Combine modified audio with original video
            print("  Combining video with modified audio...")
            cmd_combine = [
                self.ffmpeg_path,
                "-i",
                main_video,
                "-i",
                str(modified_audio),
                "-c:v",
                "copy",  # Keep original video
                "-c:a",
                "copy",  # Audio already normalized
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-shortest",
                "-y",
                output_path,
            ]

            result = subprocess.run(cmd_combine, capture_output=True, text=True)

            # Cleanup
            self._cleanup_temp_dir(temp_dir)

            if result.returncode != 0:
                print(f"  Combining failed: {result.stderr}")

            return result.returncode == 0

        except Exception as e:
            print(f"Error replacing audio segment: {e}")
            if temp_dir:
                self._cleanup_temp_dir(temp_dir)
            return False

    def create_video_with_anomaly(
        self,
        main_video: str,
        anomaly_video: str,
        output_path: str,
        anomaly_segment: AnomalySegment,
        max_duration: Optional[float] = None,
    ) -> bool:
        """
        Create video with inserted anomaly based on anomaly type

        Args:
            main_video: Path to main video
            anomaly_video: Path to anomaly video
            output_path: Output video path
            anomaly_segment: Anomaly segment information
            max_duration: Maximum output duration (truncate if main video is longer)

        Returns:
            True if successful, False otherwise
        """
        temp_dir = None
        try:
            # Create unique temp directory for this operation
            temp_dir = self._create_unique_temp_dir()

            # Handle max_duration truncation
            working_main_video = main_video
            truncated_main_video = None

            if max_duration is not None:
                main_info = self.get_video_info(main_video)
                if main_info.duration > max_duration:
                    print(
                        f"Truncating main video from {main_info.duration:.1f}s to {max_duration:.1f}s"
                    )
                    truncated_main_video = temp_dir / "truncated_main.mp4"
                    cmd = [
                        self.ffmpeg_path,
                        "-i",
                        main_video,
                        "-t",
                        str(max_duration),
                        "-c",
                        "copy",
                        "-y",
                        str(truncated_main_video),
                    ]
                    result = subprocess.run(cmd, capture_output=True, text=True)
                    if result.returncode != 0:
                        print(f"Error truncating main video: {result.stderr}")
                        self._cleanup_temp_dir(temp_dir)
                        return False
                    working_main_video = str(truncated_main_video)

            duration = anomaly_segment.end_time - anomaly_segment.start_time

            # Apply anomaly based on type
            # Each method handles its own extraction and normalization internally
            # Note: All methods now OVERLAY/REPLACE the segment, keeping total duration unchanged
            if anomaly_segment.anomaly_type == "video_only":
                # Replace video frames only, keep original audio
                success = self.replace_video_only_segment(
                    working_main_video,
                    anomaly_video,
                    output_path,
                    anomaly_segment.start_time,
                    duration,
                )
            elif anomaly_segment.anomaly_type == "audio_only":
                # Replace audio only, keep original video frames
                success = self.replace_audio_segment(
                    working_main_video,
                    anomaly_video,
                    output_path,
                    anomaly_segment.start_time,
                    duration,
                )
            elif anomaly_segment.anomaly_type == "both":
                # Replace both video and audio segments
                success = self.replace_both_segment(
                    working_main_video,
                    anomaly_video,
                    output_path,
                    anomaly_segment.start_time,
                    duration,
                )
            else:
                success = False

            # Cleanup
            self._cleanup_temp_dir(temp_dir)

            return success

        except Exception as e:
            print(f"Error creating video with anomaly: {e}")
            if temp_dir:
                self._cleanup_temp_dir(temp_dir)
            return False
