"""
Two-stage zoom-in reasoning utilities for lmms-eval.

Provides shared constants (system prompts, video sampling params) and format
parsing helpers used by the two-stage Qwen Omni evaluation model.
"""

from lmms_eval.two_stage.constants import (
    COMBINED_SYSTEM_PROMPT,
    FAST_FPS,
    FAST_MAX_FRAMES,
    FAST_RESIZED_H,
    FAST_RESIZED_W,
    FAST_VIDEO_MAX_PIXELS,
    SLOW_FPS,
    SLOW_MAX_FRAMES,
    SLOW_RESIZED_H,
    SLOW_RESIZED_W,
    SLOW_VIDEO_MAX_PIXELS,
)
from lmms_eval.two_stage.format_utils import (
    check_new_format,
    extract_answer_content,
    extract_interval_content,
    extract_thinking_content,
)

__all__ = [
    "COMBINED_SYSTEM_PROMPT",
    "FAST_FPS",
    "FAST_MAX_FRAMES",
    "FAST_RESIZED_H",
    "FAST_RESIZED_W",
    "FAST_VIDEO_MAX_PIXELS",
    "SLOW_FPS",
    "SLOW_MAX_FRAMES",
    "SLOW_RESIZED_H",
    "SLOW_RESIZED_W",
    "SLOW_VIDEO_MAX_PIXELS",
    "check_new_format",
    "extract_answer_content",
    "extract_interval_content",
    "extract_thinking_content",
]
