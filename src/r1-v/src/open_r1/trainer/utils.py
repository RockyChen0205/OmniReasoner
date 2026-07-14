"""
Utility functions for GRPO training.
Extracts mathematical and video processing utility functions.
"""

import os
from pathlib import Path
from typing import Optional

import librosa
import numpy as np
import torch


def generate_time_anchors_text(start_time, end_time, seconds_per_chunk=2.0):
    """
    生成时间标记的文本描述，用于系统提示或视频描述

    Args:
        start_time: 起始时间（秒）
        end_time: 结束时间（秒）
        seconds_per_chunk: 每个 chunk 的时长（秒）

    Returns:
        time_anchors_text: 时间标记文本，如 "Timeline markers: <0.0 seconds>, <2.0 seconds>, ..."
    """
    markers = []
    curr_time = start_time
    while curr_time < end_time:
        markers.append(f"<{curr_time:.1f} seconds>")
        curr_time += seconds_per_chunk

    return "Timeline markers: " + ", ".join(markers)


def iou_1d(a, b):
    """
    时间区间的 iou 计算

    Args:
        a: [start, end]
        b: [start, end]

    Returns:
        float: IoU 值
    """
    start_a, end_a = a
    start_b, end_b = b

    # 计算交集范围
    inter_start = max(start_a, start_b)
    inter_end = min(end_a, end_b)

    # 如果没有重叠
    if inter_start >= inter_end:
        return 0.0

    # 计算交集和并集长度
    inter_length = inter_end - inter_start
    union_length = (end_a - start_a) + (end_b - start_b) - inter_length

    # 计算 IoU
    return inter_length / union_length if union_length != 0 else 0.0


def overlap_1d(a, b):
    """
    计算一个区间在另一个区间上的重叠率

    Args:
        a: [start, end]
        b: [start, end]

    Returns:
        float: 重叠率（a 在 b 上的重叠比例）
    """
    start_a, end_a = a
    start_b, end_b = b

    # 计算交集范围
    inter_start = max(start_a, start_b)
    inter_end = min(end_a, end_b)

    # 如果没有重叠
    if inter_start >= inter_end:
        return 0.0

    # 计算交集和并集长度
    inter_length = inter_end - inter_start
    union_length = end_b - start_b

    # 计算重叠率
    return inter_length / union_length if union_length != 0 else 0.0


def extract_audio_from_video(video_path, start_time=None, end_time=None, sr=16000):
    """
    从视频文件中提取音频

    Args:
        video_path: 视频文件路径
        start_time: 开始时间（秒），None表示从头开始
        end_time: 结束时间（秒），None表示到结尾
        sr: 采样率，默认16000

    Returns:
        audio: 音频数据，numpy array
    """
    try:
        # 计算音频时长
        duration = None
        offset = 0.0
        if start_time is not None:
            offset = start_time
        if end_time is not None and start_time is not None:
            duration = end_time - start_time
        elif end_time is not None:
            duration = end_time

        # 使用 librosa 加载音频
        audio, _ = librosa.load(video_path, sr=sr, offset=offset, duration=duration)
        return audio
    except Exception as e:
        print(f"Warning: Failed to extract audio from video: {e}")
        return None


def extract_audio_segments(video_path, intervals, sr=16000):
    """
    从视频文件中提取多个时间区间的音频片段

    Args:
        video_path: 视频文件路径
        intervals: 时间区间列表，格式为 [[start1, end1], [start2, end2], ...]
        sr: 采样率，默认16000

    Returns:
        audio_segments: 音频片段列表
    """
    audio_segments = []
    for interval in intervals:
        start_time, end_time = interval
        audio = extract_audio_from_video(video_path, start_time, end_time, sr)
        if audio is not None:
            audio_segments.append(audio)
    return audio_segments


def verify_video_file(video_path: str, min_frames: int = 4) -> bool:
    """
    验证视频文件是否有效且可读取

    Args:
        video_path: 视频文件路径
        min_frames: 最小帧数要求

    Returns:
        bool: 视频是否有效
    """
    if not os.path.exists(video_path):
        print(f"[VERIFY] Video file does not exist: {video_path}")
        return False

    # 检查文件大小
    file_size = os.path.getsize(video_path)
    if file_size < 1024:  # 小于 1KB 的视频文件可能是损坏的
        print(f"[VERIFY] Video file too small ({file_size} bytes): {video_path}")
        return False

    try:
        # 尝试使用 decord 读取视频
        from decord import VideoReader, cpu

        vr = VideoReader(video_path, ctx=cpu(0))
        total_frames = len(vr)
        fps = vr.get_avg_fps()

        if total_frames < min_frames:
            print(
                f"[VERIFY] Video has too few frames ({total_frames} < {min_frames}): {video_path}"
            )
            return False

        if fps <= 0:
            print(f"[VERIFY] Invalid video fps ({fps}): {video_path}")
            return False

        # 尝试读取第一帧和最后一帧，验证视频数据完整性
        try:
            _ = vr[0].asnumpy()
            _ = vr[min(total_frames - 1, 10)].asnumpy()  # 读取第10帧或最后一帧
        except Exception as e:
            print(f"[VERIFY] Failed to read video frames: {e}")
            return False

        print(
            f"[VERIFY] Video verified OK: {video_path} ({total_frames} frames, {fps:.2f} fps)"
        )
        del vr
        return True

    except Exception as e:
        print(f"[VERIFY] Failed to verify video with decord: {e}")

        # 备用方案：使用 ffprobe 验证
        try:
            import subprocess

            cmd = [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_packets",
                "-show_entries",
                "stream=nb_read_packets",
                "-of",
                "csv=p=0",
                video_path,
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if result.returncode == 0 and result.stdout.strip():
                nb_packets = int(result.stdout.strip())
                if nb_packets >= min_frames:
                    print(
                        f"[VERIFY] Video verified OK via ffprobe: {video_path} ({nb_packets} packets)"
                    )
                    return True
                else:
                    print(
                        f"[VERIFY] Video has too few packets ({nb_packets} < {min_frames}): {video_path}"
                    )
                    return False
        except Exception as ffprobe_error:
            print(f"[VERIFY] ffprobe verification also failed: {ffprobe_error}")

        return False


def create_speed_video(
    video_path: str,
    speed_factor: float = 1.5,
    output_dir: str = "/tmp",
    video_start: float = 0.0,
    video_end: float = None,
):
    """
    创建倍速视频文件

    Args:
        video_path: 原始视频文件路径
        speed_factor: 倍速因子，1.5表示1.5倍速
        output_dir: 输出目录
        video_start: 视频开始时间（秒）
        video_end: 视频结束时间（秒）

    Returns:
        speed_video_path: 倍速视频文件路径，如果创建失败或验证失败则返回 None
    """
    # 创建输出目录
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # 生成输出文件名
    video_name = Path(video_path).stem
    speed_video_path = os.path.join(
        output_dir, f"{video_name}_speed_{speed_factor}x.mp4"
    )

    # 检查文件是否已存在（preprocess 时已验证过，直接使用）
    if os.path.exists(speed_video_path):
        print(f"Speed video already exists (pre-verified): {speed_video_path}")
        return speed_video_path

    # 如果不存在，说明 preprocess 时创建失败，没有必要再尝试
    print(f"Speed video not found, skipping creation: {speed_video_path}")
    return None


def process_video_frames_to_tensor(video_frames):
    """
    将视频帧（numpy array）转换为张量格式 [N, C, H, W]

    Args:
        video_frames: numpy array 格式的视频帧 [N, H, W, C]

    Returns:
        video_tensor: torch tensor 格式 [N, C, H, W]
    """
    if isinstance(video_frames, np.ndarray):
        video_tensor = torch.tensor(video_frames).permute(0, 3, 1, 2)
    elif isinstance(video_frames, torch.Tensor):
        if video_frames.ndim == 4 and video_frames.shape[-1] == 3:
            video_tensor = video_frames.permute(0, 3, 1, 2)
        else:
            video_tensor = video_frames
    else:
        raise ValueError(f"Unsupported video frame type: {type(video_frames)}")
    return video_tensor
