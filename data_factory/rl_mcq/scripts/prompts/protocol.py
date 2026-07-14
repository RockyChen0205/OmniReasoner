"""
Purpose: Single source of truth for prompt-protocol constants reused across the rl_mcq pipeline.

Main logic:
- Define MCQ prompt suffix once; previously duplicated in
  pipeline_tool_advantage/01_mine_mcq_tool_advantage.py and pipeline_passk/passk_common.py.
- Define ANSWER_RE once; previously duplicated in the same two files.
- Re-imports of FIRST_STAGE_PREFIX / SECOND_STAGE_PREFIX come from
  open_r1.two_stage.constants (see src/r1-v/src/open_r1/two_stage/constants.py).

Per-file prompt constructions that are NOT shared (e.g. the diagnostic
DIRECT/FORCED_TOOL constraints used only in mcq_tool_advantage_mining, or
the per-problem-type TYPE_TEMPLATE used only in composition_01_rejection_sample)
stay in the file that uses them. Pulling them here would be speculative
sharing with a single call site.

Input:
- Python import

Output:
- MCQ_SUFFIX, OPEN_ENDED_SUFFIX, ANSWER_RE
"""

from __future__ import annotations

import re


MCQ_SUFFIX = (
    "\n\nAnswer format requirement (STRICT):\n"
    "- Your output MUST contain ONLY tags, with NO extra text outside tags.\n"
    "- Use either: <think>...</think><answer>X</answer> OR <think>...</think><interval>[start, end]</interval>.\n"
    "- Final answer must be a single uppercase letter in <answer>.\n"
)


OPEN_ENDED_SUFFIX = (
    "\n\nAnswer format requirement (STRICT):\n"
    "- Your output MUST contain ONLY tags, with NO extra text outside tags.\n"
    "- Use <think>...</think><answer>...</answer> for final answer.\n"
    "- Or use <think>...</think><interval>[start, end]</interval> when zoom-in is needed.\n"
)


ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)
