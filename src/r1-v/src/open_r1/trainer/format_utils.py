"""
Format checking utilities for GRPO training.
Extracts interval/answer format validation and content extraction functions.
"""

import re

# ============================================================================
# 正则表达式模式：严格标签格式（STRICT）
# ============================================================================

# 使用捕获组提取 tag 内部内容
THINK_TAG_PATTERN = re.compile(r"<think>(.*?)</think>", re.DOTALL)
# 支持带或不带 's' 后缀的时间格式，如 [462.0, 693.0] 或 [462.0s, 693.0s]
INTERVAL_TAG_PATTERN = re.compile(
    r"<interval>\s*\[\s*[\d.]+s?\s*,\s*[\d.]+s?\s*\]\s*</interval>"
)
ANSWER_TAG_PATTERN = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)

# ============================================================================
# 任务内 answer 内容解析（用于奖励计算）
# ============================================================================

# anomaly answer 格式（在 <answer> 内）：
# type=<audio_only|video_only|both>; interval=[start, end]
_ANOMALY_TYPE_PATTERN = re.compile(
    r"\btype\b\s*[:=]?\s*(audio[_-]only|video[_-]only|both)\b", re.IGNORECASE
)
_ANOMALY_INTERVAL_PATTERN = re.compile(
    r"\binterval\b\s*[:=]?\s*\[\s*([\d.]+)\s*s?\s*,\s*([\d.]+)\s*s?\s*\]",
    re.IGNORECASE,
)

# interval 格式（STRICT）：只允许以下二选一输出之一（且 tag 外仅允许空白）：
# - <think>...</think><interval>[start, end]</interval>
# 说明：
# - 必须包含完整的 <think>...</think>（不接受缺失闭合、<interval> 在 <think> 内、或仅 <interval> 单独出现）
# - 允许时间带或不带 's' 后缀，如 [462.0, 693.0] 或 [462.0s, 693.0s]
_TIME_PAIR = r"\[\s*[\d.]+s?\s*,\s*[\d.]+s?\s*\]"
_STRICT_THINK_BODY = r"(?:(?!</think>)(?!<answer>)(?!<interval>).)*?"
INTERVAL_FORMAT_PATTERN = re.compile(
    rf"^\s*<think>{_STRICT_THINK_BODY}</think>\s*<interval>\s*{_TIME_PAIR}\s*</interval>\s*$",
    re.DOTALL,
)

# answer 格式（STRICT）：只允许以下二选一输出之一（且 tag 外仅允许空白）：
# - <think>...</think><answer>...</answer>
# 说明：
# - 必须包含完整的 <think>...</think>（不接受缺失闭合、或仅 <answer> 单独出现）
# - 避免 tag 嵌套：<think> 内不允许出现 <answer>/<interval>
_STRICT_ANSWER_BODY = r"(?:(?!</answer>)(?!<think>)(?!<answer>)(?!<interval>).)*?"
ANSWER_FORMAT_PATTERN = re.compile(
    rf"^\s*<think>{_STRICT_THINK_BODY}</think>\s*<answer>{_STRICT_ANSWER_BODY}</answer>\s*$",
    re.DOTALL,
)


def check_new_format(text):
    """
    检查文本是否符合新的格式要求（interval/answer 互斥）

    Args:
        text: 要检查的文本

    Returns:
        tuple: (is_valid, format_type, has_think, has_interval, has_answer)
        format_type: 'interval' | 'answer' | 'invalid'
    """
    has_think = bool(THINK_TAG_PATTERN.search(text))
    has_interval = bool(INTERVAL_TAG_PATTERN.search(text))
    has_answer = bool(ANSWER_TAG_PATTERN.search(text))

    # 互斥检查：不能同时有 interval 和 answer
    if has_interval and has_answer:
        return False, "invalid", has_think, has_interval, has_answer

    # 保险闸：严格模式要求必须包含 <think>...</think>
    # （避免未来有人放宽 pattern 时，<answer>/<interval> 单独出现被误判为 valid）
    if not has_think:
        return False, "invalid", has_think, has_interval, has_answer

    # 检查是否符合 interval 格式（严格无尾部输出）
    if INTERVAL_FORMAT_PATTERN.match(text):
        return True, "interval", has_think, has_interval, has_answer

    # 检查是否符合 answer 格式（严格无尾部输出）
    if ANSWER_FORMAT_PATTERN.match(text):
        return True, "answer", has_think, has_interval, has_answer

    return False, "invalid", has_think, has_interval, has_answer


def extract_thinking_content(text):
    """
    提取思考标签中的内容

    Args:
        text: 包含思考标签的文本

    Returns:
        str: 思考内容，如果没有找到则返回空字符串
    """
    match = THINK_TAG_PATTERN.search(text)
    return match.group(1).strip() if match else ""


def extract_interval_content(text):
    """
    提取区间标签中的内容

    Args:
        text: 包含区间标签的文本

    Returns:
        list: 区间列表，格式为 [[start, end], ...]，如果没有找到则返回空列表
    """
    matches = INTERVAL_TAG_PATTERN.findall(text)
    intervals = []
    for match in matches:
        # 提取数字部分
        numbers = re.findall(r"[\d.]+", match)
        if len(numbers) >= 2:
            start = float(numbers[0])
            end = float(numbers[1])
            intervals.append([start, end])
    return intervals


def extract_answer_content(text):
    """
    提取答案标签中的内容

    Args:
        text: 包含答案标签的文本

    Returns:
        str: 答案内容，如果没有找到则返回空字符串
    """
    match = ANSWER_TAG_PATTERN.search(text)
    return match.group(1).strip() if match else ""


def parse_anomaly_answer(answer_text: str):
    """
    解析 anomaly_detection 的 <answer> 内容。

    期望格式（大小写/空格不敏感）：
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
