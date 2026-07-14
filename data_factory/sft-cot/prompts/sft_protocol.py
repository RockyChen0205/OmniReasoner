"""
Purpose: Canonical prompt-protocol-v2 constants for the SFT training side.

Main logic:
- Single source of truth for the four protocol strings injected into SFT samples
  by the export scripts (50_export/09_export_sft_v1.py, 50_export/09_export_sft_lmms.py,
  common/08_extract_answer_mode_violations.py, common/08_repair_answer_mode_with_hard_pass.py,
  50_export/09_export_rewrite_single_stage_cot.py, 50_export/09_export_patch_composition_prompts.py).
- Mirrors the canonical text documented in
  data_factory/sft-cot/protocol.md section 7.3 - keep the two in sync.
- Pure-Python constants only; no I/O, no runtime side effects.

Input:
- None

Output:
- PROMPT_PROTOCOL_CORE / SYSTEM_CORE_PROMPT
- STAGE1_USER_INSTRUCTION
- STAGE2_USER_INSTRUCTION
- MCQ_TASK_POST_PROMPT
"""

from __future__ import annotations


PROMPT_PROTOCOL_CORE = (
    "You are an audio-visual assistant.\n\n"
    "Output tags only, with no text outside tags.\n"
    "Use exactly one:\n"
    "<think>...</think><interval>[start, end]</interval>\n"
    "or\n"
    "<think>...</think><answer>...</answer>\n"
    "Never output both <interval> and <answer>.\n\n"
    "All time values are in seconds on the same timeline."
)

# Alias used by the export scripts. Same value as PROMPT_PROTOCOL_CORE.
SYSTEM_CORE_PROMPT = PROMPT_PROTOCOL_CORE

STAGE1_USER_INSTRUCTION = (
    "If current evidence is sufficient, output <answer>...</answer>. "
    "Otherwise, request one zoom interval with <interval>[start, end]</interval>."
)

STAGE2_USER_INSTRUCTION = (
    "Use the provided zoom-in clip (and prior context) to output final "
    "<answer>...</answer>. Do not output <interval> in this turn."
)

MCQ_TASK_POST_PROMPT = (
    "Answer with exactly one option letter from the provided choices."
)


__all__ = [
    "PROMPT_PROTOCOL_CORE",
    "SYSTEM_CORE_PROMPT",
    "STAGE1_USER_INSTRUCTION",
    "STAGE2_USER_INSTRUCTION",
    "MCQ_TASK_POST_PROMPT",
]
