"""
用途: cold-start two-stage 视频采样参数常量与解析

主要逻辑:
- 提供与 open_r1 对齐的 fast/slow 默认参数
- 统一解析 dataset extra_kwargs 中的 two-stage 覆盖配置
- 输出结构化参数，供 coldstart_sft_dataset 直接消费

输入:
- extra_kwargs: 数据集 extra_kwargs 字典

输出:
- TwoStageVideoProfile: fast/slow 两阶段参数与强制策略开关
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict


VIDEO_IMAGE_FACTOR = 28

# Keep aligned with src/r1-v/src/open_r1/two_stage/constants.py
FAST_FRAME_TOKEN = 64
SLOW_FRAME_TOKEN = 128

FAST_MAX_FRAMES = 512
SLOW_MAX_FRAMES = 60

FAST_FPS = 1
SLOW_FPS = 2

# Stage2 runtime policy defaults:
# - clip_len <= 60s: passthrough
# - clip_len > 60s : keep visual coverage, cap audio window to first 60s
STAGE2_SHORT_THRESHOLD_SEC = 60.0
STAGE2_AUDIO_MAX_SEC = 60.0


def _video_max_pixels(frame_token: int, image_factor: int = VIDEO_IMAGE_FACTOR) -> int:
    return int(frame_token * image_factor * image_factor)


FAST_VIDEO_MAX_PIXELS = _video_max_pixels(FAST_FRAME_TOKEN)
SLOW_VIDEO_MAX_PIXELS = _video_max_pixels(SLOW_FRAME_TOKEN)


@dataclass(frozen=True)
class StageVideoParams:
    fps: float
    max_frames: int
    max_pixels: int
    min_pixels: int


@dataclass(frozen=True)
class TwoStageVideoProfile:
    fast: StageVideoParams
    slow: StageVideoParams
    force_apply: bool


def _safe_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def resolve_two_stage_video_profile(extra_kwargs: Dict[str, Any] | None) -> TwoStageVideoProfile:
    extra_kwargs = extra_kwargs or {}

    fast_max_pixels = _safe_int(extra_kwargs.get("fast_max_pixels"), FAST_VIDEO_MAX_PIXELS)
    slow_max_pixels = _safe_int(extra_kwargs.get("slow_max_pixels"), SLOW_VIDEO_MAX_PIXELS)

    fast = StageVideoParams(
        fps=_safe_float(extra_kwargs.get("fast_fps"), FAST_FPS),
        max_frames=_safe_int(extra_kwargs.get("fast_max_frames"), FAST_MAX_FRAMES),
        max_pixels=fast_max_pixels,
        min_pixels=_safe_int(extra_kwargs.get("fast_min_pixels"), fast_max_pixels),
    )
    slow = StageVideoParams(
        fps=_safe_float(extra_kwargs.get("slow_fps"), SLOW_FPS),
        max_frames=_safe_int(extra_kwargs.get("slow_max_frames"), SLOW_MAX_FRAMES),
        max_pixels=slow_max_pixels,
        min_pixels=_safe_int(extra_kwargs.get("slow_min_pixels"), slow_max_pixels),
    )

    force_apply = bool(extra_kwargs.get("force_two_stage_video_params", True))
    return TwoStageVideoProfile(fast=fast, slow=slow, force_apply=force_apply)
