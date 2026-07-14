"""
Shared constants for the two-stage (zoom-in) rollout used by training and inference.

Design goals:
- Keep system prompts and fast/slow video sampling settings in one place to avoid drift.
- Allow importing from scripts that add `open_r1/` directly to PYTHONPATH (so sibling packages
  like `trainer/`, `inference/`, `two_stage/` are importable as top-level modules).
"""

from __future__ import annotations

from typing import Dict

# ============================================================================
# Prompt protocol (turn-action, short contract)
# ============================================================================

QWEN_OMNI_ORIGINAL_SYSTEM_PROMPT = "You are an audio-visual assistant."

THINKING_SYSTEM_PROMPT = (
    "\n\nOutput tags only, with no text outside tags.\n"
    "Use exactly one:\n"
    "<think>...</think><interval>[start, end]</interval>\n"
    "or\n"
    "<think>...</think><answer>...</answer>\n"
    "Never output both <interval> and <answer>."
)

TIMEANCHOR_SYSTEM_PROMPT_SUFFIX = (
    "\n\nAll time values are in seconds on the same timeline."
)

PROMPT_PROTOCOL_CORE = (
    QWEN_OMNI_ORIGINAL_SYSTEM_PROMPT
    + THINKING_SYSTEM_PROMPT
    + TIMEANCHOR_SYSTEM_PROMPT_SUFFIX
)

SYSTEM_CORE_PROMPT = PROMPT_PROTOCOL_CORE

TURN1_ACTION_SUFFIX = (
    "\n\nIf current evidence is sufficient, output <answer>...</answer>. "
    "Otherwise, request one zoom interval with <interval>[start, end]</interval>."
)

TURN2_ACTION_SUFFIX = (
    "\n\nUse the provided zoom-in clip (and prior context) to output final "
    "<answer>...</answer>. Do not output <interval> in this turn."
)

TURN1_SYSTEM_PROMPT = SYSTEM_CORE_PROMPT
TURN2_SYSTEM_PROMPT = SYSTEM_CORE_PROMPT

# Backward-compat alias for legacy call sites.
COMBINED_SYSTEM_PROMPT = SYSTEM_CORE_PROMPT

# ============================================================================
# Two-stage prefixes
# ============================================================================

FIRST_STAGE_PREFIX = TURN1_ACTION_SUFFIX
SECOND_STAGE_PREFIX = TURN2_ACTION_SUFFIX

# ============================================================================
# Video sampling macros (Fast/Slow stages)
# Keep ALL fast/slow video params in one place to avoid drift between:
# - DataLoader prefetch (MMInfoPrefetchCollator)
# - Trainer rollout (two-stage generation)
# - Inference (two-stage generation)
# ============================================================================

VIDEO_IMAGE_FACTOR = 28

# Each frame is mapped to a fixed number of video tokens (fast vs slow stages).
FAST_FRAME_TOKEN = 64
SLOW_FRAME_TOKEN = 128

# Sampling budget per stage.
FAST_MAX_FRAMES = 512
SLOW_MAX_FRAMES = 60

# Sampling FPS per stage.
FAST_FPS = 1
SLOW_FPS = 2

# Stage2 runtime policy.
STAGE2_SHORT_THRESHOLD_SEC = 60.0
STAGE2_AUDIO_MAX_SEC = 60.0


def _video_max_pixels(frame_token: int, image_factor: int = VIDEO_IMAGE_FACTOR) -> int:
    return int(frame_token * image_factor * image_factor)


def _resized_side(max_pixels: int, image_factor: int = VIDEO_IMAGE_FACTOR) -> int:
    return int(((max_pixels / (image_factor * image_factor)) ** 0.5) * image_factor)


FAST_VIDEO_MAX_PIXELS = _video_max_pixels(FAST_FRAME_TOKEN)
SLOW_VIDEO_MAX_PIXELS = _video_max_pixels(SLOW_FRAME_TOKEN)

FAST_RESIZED_SIDE = _resized_side(FAST_VIDEO_MAX_PIXELS)
SLOW_RESIZED_SIDE = _resized_side(SLOW_VIDEO_MAX_PIXELS)

FAST_RESIZED_H = FAST_RESIZED_SIDE
FAST_RESIZED_W = FAST_RESIZED_SIDE
SLOW_RESIZED_H = SLOW_RESIZED_SIDE
SLOW_RESIZED_W = SLOW_RESIZED_SIDE

# ============================================================================
# Omni multimodal defaults
# ============================================================================

DEFAULT_AUDIO_SAMPLE_RATE = 16000
DEFAULT_LIMIT_MM_PER_PROMPT: Dict[str, int] = {"video": 2, "audio": 2, "image": 4}
