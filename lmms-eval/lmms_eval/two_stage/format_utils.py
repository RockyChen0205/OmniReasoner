"""
Format checking utilities for two-stage zoom-in reasoning.

Extracts interval/answer format validation and content extraction functions.
Mirrors the training utilities from:
    src/r1-v/src/open_r1/trainer/format_utils.py
"""

import re

# ============================================================================
# Regex patterns: strict tag format
# ============================================================================

THINK_TAG_PATTERN = re.compile(r"<think>(.*?)</think>", re.DOTALL)
# Supports time with or without 's' suffix, e.g. [462.0, 693.0] or [462.0s, 693.0s]
INTERVAL_TAG_PATTERN = re.compile(
    r"<interval>\s*\[\s*[\d.]+s?\s*,\s*[\d.]+s?\s*\]\s*</interval>"
)
ANSWER_TAG_PATTERN = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)

# Strict interval format: <think>...</think><interval>[start, end]</interval>
_TIME_PAIR = r"\[\s*[\d.]+s?\s*,\s*[\d.]+s?\s*\]"
_STRICT_THINK_BODY = r"(?:(?!</think>)(?!<answer>)(?!<interval>).)*?"
INTERVAL_FORMAT_PATTERN = re.compile(
    rf"^\s*<think>{_STRICT_THINK_BODY}</think>\s*<interval>\s*{_TIME_PAIR}\s*</interval>\s*$",
    re.DOTALL,
)

# Strict answer format: <think>...</think><answer>...</answer>
_STRICT_ANSWER_BODY = r"(?:(?!</answer>)(?!<think>)(?!<answer>)(?!<interval>).)*?"
ANSWER_FORMAT_PATTERN = re.compile(
    rf"^\s*<think>{_STRICT_THINK_BODY}</think>\s*<answer>{_STRICT_ANSWER_BODY}</answer>\s*$",
    re.DOTALL,
)

# Anomaly answer format inside <answer> tag:
# type=<audio_only|video_only|both>; interval=[start, end]
_ANOMALY_TYPE_PATTERN = re.compile(
    r"\btype\b\s*[:=]?\s*(audio[_-]only|video[_-]only|both)\b", re.IGNORECASE
)
_ANOMALY_INTERVAL_PATTERN = re.compile(
    r"\binterval\b\s*[:=]?\s*\[\s*([\d.]+)\s*s?\s*,\s*([\d.]+)\s*s?\s*\]",
    re.IGNORECASE,
)


def check_new_format(text: str):
    """
    Check whether text conforms to the two-stage format (interval/answer mutually exclusive).

    Args:
        text: Text to validate.

    Returns:
        tuple: (is_valid, format_type, has_think, has_interval, has_answer)
            format_type: 'interval' | 'answer' | 'invalid'
    """
    has_think = bool(THINK_TAG_PATTERN.search(text))
    has_interval = bool(INTERVAL_TAG_PATTERN.search(text))
    has_answer = bool(ANSWER_TAG_PATTERN.search(text))

    # Mutual exclusion: cannot have both interval and answer
    if has_interval and has_answer:
        return False, "invalid", has_think, has_interval, has_answer

    # Must have <think>...</think>
    if not has_think:
        return False, "invalid", has_think, has_interval, has_answer

    # Check strict interval format
    if INTERVAL_FORMAT_PATTERN.match(text):
        return True, "interval", has_think, has_interval, has_answer

    # Check strict answer format
    if ANSWER_FORMAT_PATTERN.match(text):
        return True, "answer", has_think, has_interval, has_answer

    return False, "invalid", has_think, has_interval, has_answer


def extract_thinking_content(text: str) -> str:
    """Extract content from <think>...</think> tags."""
    match = THINK_TAG_PATTERN.search(text)
    return match.group(1).strip() if match else ""


def extract_interval_content(text: str):
    """
    Extract interval(s) from <interval>...</interval> tags.

    Returns:
        list: List of [start, end] pairs as floats.
    """
    matches = INTERVAL_TAG_PATTERN.findall(text)
    intervals = []
    for match in matches:
        numbers = re.findall(r"[\d.]+", match)
        if len(numbers) >= 2:
            start = float(numbers[0])
            end = float(numbers[1])
            intervals.append([start, end])
    return intervals


def extract_answer_content(text: str) -> str:
    """Extract content from <answer>...</answer> tags."""
    match = ANSWER_TAG_PATTERN.search(text)
    return match.group(1).strip() if match else ""


def parse_anomaly_answer(answer_text: str):
    """
    Parse anomaly_detection answer content.

    Expected format (case/space insensitive):
        type=<audio_only|video_only|both>; interval=[start, end]

    Returns:
        tuple[str, list[float, float]] | None
    """
    if not isinstance(answer_text, str):
        return None
    s = answer_text.strip()
    if not s:
        return None

    m_type = _ANOMALY_TYPE_PATTERN.search(s)
    m_int = _ANOMALY_INTERVAL_PATTERN.search(s)
    if not m_type or not m_int:
        return None

    anomaly_type = m_type.group(1).lower().replace("-", "_")
    try:
        start = float(m_int.group(1))
        end = float(m_int.group(2))
    except ValueError:
        return None

    if end <= start:
        return None

    if anomaly_type not in {"audio_only", "video_only", "both"}:
        return None

    return anomaly_type, [start, end]
