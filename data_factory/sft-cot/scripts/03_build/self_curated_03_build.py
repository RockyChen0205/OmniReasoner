#!/usr/bin/env python3
"""
Purpose: Build two-stage hindsight SFT trajectories for self_curated (composition multiple_choice/open_ended + anomaly detection branches).

Main logic:
- Read the pool JSONL output by 10_pool/self_curated_prepare_pool.py
- Branch to composition / anomaly specific prompts and rendering logic by dataset_type
- Reuse MediaSandbox, GeminiInlineClient, checkpoint, and streaming writers from 30_build_cgbench
- Generate unified 3/5-turn conversation samples (open_r1.coldstart_sft.v2)

Input:
- --input_pool_jsonl: self_curated_pool.jsonl (output of script 10)
- --output_jsonl / --checkpoint_path / --gemini_* / --ffmpeg_* etc. (same as 30)

Output:
- [output_jsonl]: Two-stage SFT samples (composition + anomaly mix)
- [checkpoint_path]: Checkpoint
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

# Import shared infra from the CG-Bench script (same directory).
_script_dir = str(Path(__file__).resolve().parent)
if _script_dir not in sys.path:
    sys.path.insert(0, _script_dir)
_cgbench = importlib.import_module("cgbench_03_build")

COMBINED_SYSTEM_PROMPT = _cgbench.COMBINED_SYSTEM_PROMPT
MediaSandbox = _cgbench.MediaSandbox
GeminiInlineClient = _cgbench.GeminiInlineClient
ThreadLocalClientFactory = _cgbench.ThreadLocalClientFactory
RunCheckpoint = _cgbench.RunCheckpoint
StreamingWriters = _cgbench.StreamingWriters
StreamingJsonlWriter = _cgbench.StreamingJsonlWriter
parse_json_object = _cgbench.parse_json_object
format_interval_completion = _cgbench.format_interval_completion
format_answer_completion = _cgbench.format_answer_completion
effective_stage1_fps = _cgbench.effective_stage1_fps
effective_stage2_fps = _cgbench.effective_stage2_fps
clamp_stage1_teacher_interval = _cgbench.clamp_stage1_teacher_interval
clamp_interval = _cgbench.clamp_interval
first_gt_interval = _cgbench.first_gt_interval
build_mcq_text = _cgbench.build_mcq_text
letters = _cgbench.letters
stable_hash = _cgbench.stable_hash
iter_jsonl = _cgbench.iter_jsonl
extract_jsonl_ids = _cgbench.extract_jsonl_ids
ensure_parent = _cgbench.ensure_parent
build_stage1_user_content = _cgbench.build_stage1_user_content
build_stage2_user_content = _cgbench.build_stage2_user_content

STAGE1_INTERVAL_MIN_DEFAULT = _cgbench.STAGE1_INTERVAL_MIN_DEFAULT
STAGE1_INTERVAL_MAX_DEFAULT = _cgbench.STAGE1_INTERVAL_MAX_DEFAULT
STAGE2_SHORT_THRESHOLD_SEC = _cgbench.STAGE2_SHORT_THRESHOLD_SEC
STAGE2_AUDIO_MAX_SEC = _cgbench.STAGE2_AUDIO_MAX_SEC
TEACHER_AUDIO_POLICY_TRIM = _cgbench.TEACHER_AUDIO_POLICY_TRIM
TEACHER_AUDIO_POLICIES = _cgbench.TEACHER_AUDIO_POLICIES

# Import self_curated prompts from single source
_prompts_dir = str(Path(__file__).resolve().parents[2] / "prompts")
if _prompts_dir not in sys.path:
    sys.path.insert(0, _prompts_dir)
from self_curated_prompts import (
    COMPOSITION_TEACHER_SYS_STAGE1,
    COMPOSITION_TEACHER_SYS_STAGE2,
    COMPOSITION_OPEN_ENDED_TEACHER_SYS_STAGE1,
    COMPOSITION_OPEN_ENDED_TEACHER_SYS_STAGE2,
    COMPOSITION_INTRO_TEMPLATE,
    MCQ_ANSWER_FORMAT_APPENDIX,
    OPEN_ENDED_ANSWER_FORMAT_APPENDIX,
    ANOMALY_TEACHER_SYS_STAGE1,
    ANOMALY_TEACHER_SYS_STAGE2,
    ANOMALY_STUDENT_TASK,
)

DEFAULT_PROMPT_MODULE = "self_curated_prompts"
REQUIRED_PROMPT_EXPORTS = (
    "COMPOSITION_TEACHER_SYS_STAGE1",
    "COMPOSITION_TEACHER_SYS_STAGE2",
    "COMPOSITION_OPEN_ENDED_TEACHER_SYS_STAGE1",
    "COMPOSITION_OPEN_ENDED_TEACHER_SYS_STAGE2",
    "COMPOSITION_INTRO_TEMPLATE",
    "MCQ_ANSWER_FORMAT_APPENDIX",
    "OPEN_ENDED_ANSWER_FORMAT_APPENDIX",
    "ANOMALY_TEACHER_SYS_STAGE1",
    "ANOMALY_TEACHER_SYS_STAGE2",
    "ANOMALY_STUDENT_TASK",
)


def load_prompt_module_constants(prompt_module: str) -> Dict[str, str]:
    module_name = str(prompt_module).strip() or DEFAULT_PROMPT_MODULE
    mod = importlib.import_module(module_name)
    missing = [name for name in REQUIRED_PROMPT_EXPORTS if not hasattr(mod, name)]
    if missing:
        raise AttributeError(f"prompt module missing required exports: {missing}")
    return {name: getattr(mod, name) for name in REQUIRED_PROMPT_EXPORTS}


def apply_prompt_module_constants(prompt_module: str) -> str:
    constants = load_prompt_module_constants(prompt_module)
    for name, value in constants.items():
        globals()[name] = value
    return str(prompt_module).strip() or DEFAULT_PROMPT_MODULE


def build_composition_student_text(
    segment_description: str,
    question: str,
    choices: List[str],
) -> str:
    mcq_block = build_mcq_text(question, choices)
    label_space = letters(len(choices))
    labels_csv = "/".join(label_space)
    intro = COMPOSITION_INTRO_TEMPLATE.format(segment_description=segment_description)
    appendix = MCQ_ANSWER_FORMAT_APPENDIX.format(labels_csv=labels_csv)
    return f"{intro}\n{mcq_block}\n\n{appendix}"


def build_composition_open_ended_student_text(
    segment_description: str,
    question: str,
) -> str:
    intro = COMPOSITION_INTRO_TEMPLATE.format(segment_description=segment_description)
    question_block = f"Question:\n{question}"
    return f"{intro}\n{question_block}\n\n{OPEN_ENDED_ANSWER_FORMAT_APPENDIX}"


def build_composition_teacher_task_s1(
    *,
    composition_intro: str,
    mcq_block: str,
    gt_label: str,
    gt_interval: List[float],
    duration: float,
    valid_labels: str,
    min_interval_s: float,
    max_interval_s: float,
    stage2_short_threshold_sec: float,
    stage2_audio_max_sec: float,
) -> str:
    return (
        "HINDSIGHT TEACHER MODE (Stage-1 global skim) — COMPOSITION / MULTI-SEGMENT.\n\n"
        "You are given a low-quality full-video overview. Simulate first-pass reasoning before zoom.\n\n"
        f"{composition_intro}\n"
        f"{mcq_block}\n\n"
        "Supervision (for teacher only — do not leak verbatim into user-facing reasoning style):\n"
        f"Reference answer: {gt_label}\n"
        f"Reference interval (seconds): [{gt_interval[0]:.1f}, {gt_interval[1]:.1f}]\n"
        f"Video duration: {duration:.1f} seconds\n\n"
        "Decision policy:\n"
        "- decision='interval' if you need zoom-in evidence to answer reliably\n"
        "- decision='answer' if the global overview is already sufficient\n"
        f"- if decision='interval', interval length should prefer {min_interval_s:.0f} to {max_interval_s:.0f} seconds when possible\n"
        "Stage2 media contract (fixed):\n"
        f"- if interval length <= {stage2_short_threshold_sec:.0f}s: zoom audio covers [start, end]\n"
        f"- if interval length > {stage2_short_threshold_sec:.0f}s: zoom audio covers only [start, start+{stage2_audio_max_sec:.0f}s]\n"
        "- zoom video always covers [start, end]\n"
        "- choose interval so decisive audio evidence stays inside the available audio window\n"
        f"- answer must be one letter from: {valid_labels}\n\n"
        "Return JSON only with keys:\n"
        '{"think_stage1":"...","decision":"interval|answer","interval":[s,e],"answer":"X"}\n'
    )


def build_composition_teacher_task_s2(
    *,
    mcq_block: str,
    gt_label: str,
    zoom_interval: List[float],
    valid_labels: str,
    stage2_short_threshold_sec: float,
    stage2_audio_max_sec: float,
) -> str:
    return (
        "HINDSIGHT TEACHER MODE (Stage-2 zoom verification) — COMPOSITION / MULTI-SEGMENT.\n\n"
        "Continue from previous turns. Use the zoom clip as tool-return evidence and produce the final option.\n\n"
        f"{mcq_block}\n\n"
        f"Zoom interval (seconds): [{zoom_interval[0]:.1f}, {zoom_interval[1]:.1f}]\n\n"
        "Stage2 media contract for this clip:\n"
        f"- let L = end - start\n"
        f"- if L <= {stage2_short_threshold_sec:.0f}s: audio evidence can come from [start, end]\n"
        f"- if L > {stage2_short_threshold_sec:.0f}s: audio evidence is available only in [start, start+{stage2_audio_max_sec:.0f}s]\n"
        f"- when L > {stage2_short_threshold_sec:.0f}s, do not claim late audio cues beyond start+{stage2_audio_max_sec:.0f}s\n"
        "- visual evidence still spans [start, end]\n\n"
        "Supervision (teacher only):\n"
        f"Reference answer: {gt_label}\n"
        f"Answer must be one letter from: {valid_labels}\n\n"
        "Return JSON only with keys:\n"
        '{"think_stage2":"...","answer":"X"}\n'
    )


def build_composition_open_ended_teacher_task_s1(
    *,
    composition_intro: str,
    question: str,
    reference_answer: str,
    gt_interval: List[float],
    duration: float,
    min_interval_s: float,
    max_interval_s: float,
    stage2_short_threshold_sec: float,
    stage2_audio_max_sec: float,
) -> str:
    return (
        "HINDSIGHT TEACHER MODE (Stage-1 global skim) — COMPOSITION / OPEN-ENDED.\n\n"
        "You are given a low-quality full-video overview. Simulate first-pass reasoning before zoom.\n\n"
        f"{composition_intro}\n"
        f"Question:\n{question}\n\n"
        "Supervision (for teacher only — do not leak verbatim into user-facing reasoning style):\n"
        f"Reference answer: {reference_answer}\n"
        f"Reference interval (seconds): [{gt_interval[0]:.1f}, {gt_interval[1]:.1f}]\n"
        f"Video duration: {duration:.1f} seconds\n\n"
        "Decision policy:\n"
        "- decision='interval' if you need zoom-in evidence to answer reliably\n"
        "- decision='answer' if the global overview is already sufficient\n"
        f"- if decision='interval', interval length should prefer {min_interval_s:.0f} to {max_interval_s:.0f} seconds when possible\n"
        "Stage2 media contract (fixed):\n"
        f"- if interval length <= {stage2_short_threshold_sec:.0f}s: zoom audio covers [start, end]\n"
        f"- if interval length > {stage2_short_threshold_sec:.0f}s: zoom audio covers only [start, start+{stage2_audio_max_sec:.0f}s]\n"
        "- zoom video always covers [start, end]\n"
        "- choose interval so decisive audio evidence stays inside the available audio window\n\n"
        "Return JSON only with keys:\n"
        '{"think_stage1":"...","decision":"interval|answer","interval":[s,e],"answer":"short text"}\n'
    )


def build_composition_open_ended_teacher_task_s2(
    *,
    question: str,
    reference_answer: str,
    zoom_interval: List[float],
    stage2_short_threshold_sec: float,
    stage2_audio_max_sec: float,
) -> str:
    return (
        "HINDSIGHT TEACHER MODE (Stage-2 zoom verification) — COMPOSITION / OPEN-ENDED.\n\n"
        "Continue from previous turns. Use the zoom clip as tool-return evidence and produce the final short answer.\n\n"
        f"Question:\n{question}\n\n"
        f"Zoom interval (seconds): [{zoom_interval[0]:.1f}, {zoom_interval[1]:.1f}]\n\n"
        "Stage2 media contract for this clip:\n"
        f"- let L = end - start\n"
        f"- if L <= {stage2_short_threshold_sec:.0f}s: audio evidence can come from [start, end]\n"
        f"- if L > {stage2_short_threshold_sec:.0f}s: audio evidence is available only in [start, start+{stage2_audio_max_sec:.0f}s]\n"
        f"- when L > {stage2_short_threshold_sec:.0f}s, do not claim late audio cues beyond start+{stage2_audio_max_sec:.0f}s\n"
        "- visual evidence still spans [start, end]\n\n"
        "Supervision (teacher only):\n"
        f"Reference answer: {reference_answer}\n\n"
        "Return JSON only with keys:\n"
        '{"think_stage2":"...","answer":"short text"}\n'
    )


def build_anomaly_teacher_task_s1(
    *,
    question: str,
    gt_type: str,
    gt_interval: List[float],
    duration: float,
    suggested_interval: List[float],
    min_interval_s: float,
    max_interval_s: float,
    stage1_mode: str,
    stage2_short_threshold_sec: float,
    stage2_audio_max_sec: float,
) -> str:
    return (
        "HINDSIGHT TEACHER MODE (Stage-1) — ANOMALY DETECTION.\n\n"
        "Watch the low-quality global overview (video + audio).\n\n"
        f"Task:\n{question}\n\n"
        "Constructed rollout hint (pipeline only, not shown to student):\n"
        f"Stage1 mode preference: {stage1_mode}   (interval => request zoom; answer => answer without zoom if confident)\n\n"
        f"Suggested zoom interval (seconds) for teacher alignment: [{suggested_interval[0]:.1f}, {suggested_interval[1]:.1f}]\n"
        f"Video duration: {duration:.1f} seconds\n"
        f"If requesting zoom, prefer interval length between {min_interval_s:.0f} and {max_interval_s:.0f} seconds when possible.\n\n"
        "Stage2 media contract (fixed):\n"
        f"- if interval length <= {stage2_short_threshold_sec:.0f}s: zoom audio covers [start, end]\n"
        f"- if interval length > {stage2_short_threshold_sec:.0f}s: zoom audio covers only [start, start+{stage2_audio_max_sec:.0f}s]\n"
        "- zoom video always covers [start, end]\n"
        "- choose interval so decisive audio evidence stays inside the available audio window.\n\n"
        "Supervision (teacher only — do not leak):\n"
        f"Reference type: {gt_type}\n"
        f"Reference interval (seconds): [{gt_interval[0]:.1f}, {gt_interval[1]:.1f}]\n\n"
        "Return JSON only with keys:\n"
        "think_stage1, decision, interval, answer_direct\n"
    )


def build_anomaly_teacher_task_s2(
    *,
    question: str,
    gt_type: str,
    gt_interval: List[float],
    zoom_interval: List[float],
    stage2_short_threshold_sec: float,
    stage2_audio_max_sec: float,
) -> str:
    return (
        "HINDSIGHT TEACHER MODE (Stage-2) — ANOMALY DETECTION.\n\n"
        "You have prior global reasoning from Stage 1. Now inspect the ZOOM clip only for fine-grained evidence.\n\n"
        f"Task (reminder):\n{question}\n\n"
        f"Zoom interval (seconds): [{zoom_interval[0]:.1f}, {zoom_interval[1]:.1f}]\n\n"
        "Stage2 media contract for this clip:\n"
        f"- let L = end - start\n"
        f"- if L <= {stage2_short_threshold_sec:.0f}s: audio evidence can come from [start, end]\n"
        f"- if L > {stage2_short_threshold_sec:.0f}s: audio evidence is available only in [start, start+{stage2_audio_max_sec:.0f}s]\n"
        f"- when L > {stage2_short_threshold_sec:.0f}s, do not claim late audio cues beyond start+{stage2_audio_max_sec:.0f}s\n"
        "- visual evidence still spans [start, end]\n\n"
        "Supervision (teacher only):\n"
        f"Reference type: {gt_type}\n"
        f"Reference interval (seconds): [{gt_interval[0]:.1f}, {gt_interval[1]:.1f}]\n\n"
        "Return JSON only with keys:\n"
        "think_stage2, final_answer\n"
        "where final_answer is exactly: type=<audio_only|video_only|both>; interval=[start, end]\n"
    )


def format_anomaly_answer(anomaly_type: str, interval: List[float]) -> str:
    return f"type={anomaly_type}; interval=[{interval[0]:.1f}, {interval[1]:.1f}]"


# ─────────────────────────────────────────────────────────────────────────────
# BuildResult
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class BuildResult:
    sample_id: str
    sample: Optional[Dict[str, Any]]
    metadata: Optional[Dict[str, Any]]
    error_code: Optional[str]
    error_message: Optional[str]


def load_allowlist_ids(path: str) -> Optional[set[str]]:
    path_text = str(path).strip()
    if not path_text:
        return None
    allowlist: set[str] = set()
    with Path(path_text).open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    sid = str(obj.get("id", "")).strip()
                    if sid:
                        allowlist.add(sid)
                        continue
                if isinstance(obj, str):
                    sid = str(obj).strip()
                    if sid:
                        allowlist.add(sid)
                        continue
            except Exception:
                pass
            allowlist.add(s)
    return allowlist


# ─────────────────────────────────────────────────────────────────────────────
# Composition process
# ─────────────────────────────────────────────────────────────────────────────


def process_composition(
    row: Dict[str, Any],
    *,
    media: "MediaSandbox",
    client_factory: "ThreadLocalClientFactory",
    audio_policy: str,
    media_pipeline_mode: str,
    stage1_interval_min_s: float,
    stage1_interval_max_s: float,
    stage2_short_threshold_sec: float,
    stage2_audio_max_sec: float,
    min_think_stage1: int,
    min_think_stage2: int,
    strict_teacher: bool,
    media_qc_enabled: bool,
    black_qc_enabled: bool,
    qc_black_sample_points: int,
    qc_black_yavg_threshold: float,
    qc_black_fail_ratio: float,
    qc_fail_writer: "StreamingJsonlWriter",
    gemini_model: str,
) -> BuildResult:
    sample_id = str(row.get("id", "")).strip()
    video_path = str(row.get("video_path", "")).strip()
    video_uid = stable_hash(video_path)

    try:
        if not video_path or not os.path.exists(video_path):
            return BuildResult(
                sample_id, None, None, "missing_video", f"video not found: {video_path}"
            )

        duration = float(row.get("duration", 0.0) or 0.0)
        if duration <= 0.0:
            duration = media.probe_duration(video_path)

        problem_type = str(row.get("problem_type", "multiple_choice")).strip().lower()
        if problem_type not in {"multiple_choice", "open_ended"}:
            problem_type = "multiple_choice"
        question = str(row.get("question", ""))
        seg_desc = str(row.get("segment_description", ""))
        gt_interval = clamp_interval(
            first_gt_interval(row.get("gt_intervals"), duration), duration
        )
        intro = COMPOSITION_INTRO_TEMPLATE.format(segment_description=seg_desc)
        s1_system_prompt = COMPOSITION_TEACHER_SYS_STAGE1
        s2_system_prompt = COMPOSITION_TEACHER_SYS_STAGE2
        stage2_pipeline = "self_curated_composition"
        correct_answer = ""
        mcq_block: Optional[str] = None
        labels_csv = ""

        if problem_type == "open_ended":
            correct_answer = str(
                row.get("answer") or row.get("correct_answer") or ""
            ).strip()
            if not correct_answer:
                return BuildResult(
                    sample_id,
                    None,
                    None,
                    "invalid_reference_answer",
                    "reference answer missing",
                )
            student_text = build_composition_open_ended_student_text(
                seg_desc, question
            )
            s1_teacher_task = build_composition_open_ended_teacher_task_s1(
                composition_intro=intro,
                question=question,
                reference_answer=correct_answer,
                gt_interval=gt_interval,
                duration=duration,
                min_interval_s=stage1_interval_min_s,
                max_interval_s=stage1_interval_max_s,
                stage2_short_threshold_sec=stage2_short_threshold_sec,
                stage2_audio_max_sec=stage2_audio_max_sec,
            )
            s1_system_prompt = COMPOSITION_OPEN_ENDED_TEACHER_SYS_STAGE1
            s2_system_prompt = COMPOSITION_OPEN_ENDED_TEACHER_SYS_STAGE2
            stage2_pipeline = "self_curated_composition_open_ended"
        else:
            choices = row.get("choices")
            if not isinstance(choices, list) or len(choices) == 0:
                return BuildResult(
                    sample_id, None, None, "invalid_choices", "choices missing"
                )
            correct_answer = str(row.get("correct_answer", "A")).strip().upper()
            label_space = letters(len(choices))
            if correct_answer not in label_space:
                correct_answer = label_space[0]
            labels_csv = ", ".join(label_space)
            student_text = build_composition_student_text(seg_desc, question, choices)
            mcq_block = build_mcq_text(question, choices)
            s1_teacher_task = build_composition_teacher_task_s1(
                composition_intro=intro,
                mcq_block=mcq_block,
                gt_label=correct_answer,
                gt_interval=gt_interval,
                duration=duration,
                valid_labels=labels_csv,
                min_interval_s=stage1_interval_min_s,
                max_interval_s=stage1_interval_max_s,
                stage2_short_threshold_sec=stage2_short_threshold_sec,
                stage2_audio_max_sec=stage2_audio_max_sec,
            )

        muted_full: Optional[str] = None
        if media_pipeline_mode == "muted_cache":
            muted_full = media.build_muted_full(
                video_uid=video_uid, src_path=video_path
            )

        s1_fps = effective_stage1_fps(duration)
        s1_video = media.build_stage1_lowq(
            video_uid=video_uid,
            src_path=video_path,
            muted_full_path=muted_full,
            fps=s1_fps,
            audio_policy=audio_policy,
        )

        if media_qc_enabled:
            s1_ok, s1_qc = media.run_basic_qc(
                video_path=s1_video, stage_name="stage1_lowq", require_audio=True
            )
            if not s1_ok:
                qc_fail_writer.write(
                    {
                        "sample_id": sample_id,
                        "error_code": "qc_failed_stage1_lowq",
                        "qc": s1_qc,
                    }
                )
                return BuildResult(
                    sample_id,
                    None,
                    None,
                    "qc_failed_stage1_lowq",
                    str(s1_qc.get("reason", "")),
                )
            if black_qc_enabled:
                s1_b_ok, s1_b_qc = media.run_black_frame_qc(
                    video_path=s1_video,
                    stage_name="stage1_lowq",
                    sample_points=qc_black_sample_points,
                    black_yavg_threshold=qc_black_yavg_threshold,
                    black_fail_ratio=qc_black_fail_ratio,
                )
                if not s1_b_ok:
                    qc_fail_writer.write(
                        {
                            "sample_id": sample_id,
                            "error_code": "qc_failed_stage1_blackframe",
                            "qc": s1_b_qc,
                        }
                    )
                    return BuildResult(
                        sample_id,
                        None,
                        None,
                        "qc_failed_stage1_blackframe",
                        str(s1_b_qc.get("reason", "")),
                    )

        c = client_factory.get()
        t0 = time.time()
        s1_obj = c.generate_json(
            video_path=s1_video,
            system_prompt=s1_system_prompt,
            user_prompt=s1_teacher_task,
        )
        t1 = time.time()

        think_s1 = str(s1_obj.get("think_stage1", "")).strip()
        decision = str(s1_obj.get("decision", "interval")).strip().lower()
        if decision not in {"interval", "answer"}:
            decision = "interval"

        raw_interval = s1_obj.get("interval")
        parsed_interval: Optional[List[float]] = None
        if isinstance(raw_interval, list) and len(raw_interval) >= 2:
            try:
                parsed_interval = [float(raw_interval[0]), float(raw_interval[1])]
            except Exception:
                pass

        zoom_interval: Optional[List[float]] = None
        if decision == "interval":
            zoom_interval = clamp_stage1_teacher_interval(
                parsed_interval or gt_interval,
                duration,
                min_len_s=stage1_interval_min_s,
                max_len_s=stage1_interval_max_s,
            )

        if len(think_s1) < min_think_stage1:
            if strict_teacher:
                return BuildResult(
                    sample_id, None, None, "short_think_stage1", f"len={len(think_s1)}"
                )
            think_s1 = "I inspect the global video context and identify key evidence before deciding whether zoom is needed."

        if decision == "answer":
            if problem_type == "open_ended":
                answer_text = str(s1_obj.get("answer", "")).strip() or correct_answer
            else:
                answer_text = correct_answer
            stage1_completion = format_answer_completion(think_s1, answer_text)
            stage1_interval = None
        else:
            assert zoom_interval is not None
            stage1_completion = format_interval_completion(think_s1, zoom_interval)
            stage1_interval = [float(zoom_interval[0]), float(zoom_interval[1])]

        s2_video: Optional[str] = None
        s2_fps: Optional[float] = None
        stage2_completion: Optional[str] = None
        stage2_latency_s: Optional[float] = None

        if decision == "interval":
            assert zoom_interval is not None
            clip_len = max(0.1, float(zoom_interval[1] - zoom_interval[0]))
            s2_fps = effective_stage2_fps(clip_len)
            s2_video = media.build_stage2_clip(
                video_uid=video_uid,
                src_path=video_path,
                muted_full_path=muted_full,
                start=float(zoom_interval[0]),
                end=float(zoom_interval[1]),
                fps=s2_fps,
                audio_policy=audio_policy,
                stage2_short_threshold_sec=stage2_short_threshold_sec,
                stage2_audio_max_sec=stage2_audio_max_sec,
            )
            if media_qc_enabled:
                s2_ok, s2_qc = media.run_basic_qc(
                    video_path=s2_video, stage_name="stage2_clip", require_audio=True
                )
                if not s2_ok:
                    qc_fail_writer.write(
                        {
                            "sample_id": sample_id,
                            "error_code": "qc_failed_stage2_clip",
                            "qc": s2_qc,
                        }
                    )
                    return BuildResult(
                        sample_id,
                        None,
                        None,
                        "qc_failed_stage2_clip",
                        str(s2_qc.get("reason", "")),
                    )
                if black_qc_enabled:
                    s2_b_ok, s2_b_qc = media.run_black_frame_qc(
                        video_path=s2_video,
                        stage_name="stage2_clip",
                        sample_points=qc_black_sample_points,
                        black_yavg_threshold=qc_black_yavg_threshold,
                        black_fail_ratio=qc_black_fail_ratio,
                    )
                    if not s2_b_ok:
                        qc_fail_writer.write(
                            {
                                "sample_id": sample_id,
                                "error_code": "qc_failed_stage2_blackframe",
                                "qc": s2_b_qc,
                            }
                        )
                        return BuildResult(
                            sample_id,
                            None,
                            None,
                            "qc_failed_stage2_blackframe",
                            str(s2_b_qc.get("reason", "")),
                        )

            # Teacher Stage2
            if problem_type == "open_ended":
                s2_teacher_task = build_composition_open_ended_teacher_task_s2(
                    question=question,
                    reference_answer=correct_answer,
                    zoom_interval=zoom_interval,
                    stage2_short_threshold_sec=stage2_short_threshold_sec,
                    stage2_audio_max_sec=stage2_audio_max_sec,
                )
            else:
                assert mcq_block is not None
                s2_teacher_task = build_composition_teacher_task_s2(
                    mcq_block=mcq_block,
                    gt_label=correct_answer,
                    zoom_interval=zoom_interval,
                    valid_labels=labels_csv,
                    stage2_short_threshold_sec=stage2_short_threshold_sec,
                    stage2_audio_max_sec=stage2_audio_max_sec,
                )
            s2_obj = c.generate_json_from_turns(
                system_prompt=s2_system_prompt,
                turns=[
                    {
                        "role": "user",
                        "parts": [
                            {"type": "video", "video": s1_video},
                            {"type": "text", "text": s1_teacher_task},
                        ],
                    },
                    {
                        "role": "assistant",
                        "parts": [{"type": "text", "text": stage1_completion}],
                    },
                    {
                        "role": "user",
                        "parts": [
                            {"type": "text", "text": s2_teacher_task},
                            {"type": "video", "video": s2_video},
                        ],
                    },
                ],
            )
            t2 = time.time()

            think_s2 = str(s2_obj.get("think_stage2", "")).strip()
            if len(think_s2) < min_think_stage2:
                if strict_teacher:
                    return BuildResult(
                        sample_id, None, None, "short_think_stage2", f"len={len(think_s2)}"
                    )
                think_s2 = "I verify the zoomed evidence and map it to the correct option before finalizing the answer."

            if problem_type == "open_ended":
                answer_text = str(s2_obj.get("answer", "")).strip() or correct_answer
            else:
                answer_text = correct_answer
            stage2_completion = format_answer_completion(think_s2, answer_text)
            stage2_latency_s = round(t2 - t1, 3)

        messages: List[Dict[str, Any]] = [
            {
                "role": "system",
                "content": [{"type": "text", "text": COMBINED_SYSTEM_PROMPT}],
            },
            {
                "role": "user",
                "content": build_stage1_user_content(video_path, student_text, s1_fps),
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": stage1_completion}],
            },
        ]
        if decision == "interval":
            assert zoom_interval is not None
            assert s2_fps is not None
            assert stage2_completion is not None
            stage2_user_prompt = f"Zoom-in video clip [{zoom_interval[0]:.1f}, {zoom_interval[1]:.1f}] seconds:"
            messages.extend(
                [
                    {
                        "role": "user",
                        "content": build_stage2_user_content(
                            video_path, stage2_user_prompt, zoom_interval, s2_fps
                        ),
                    },
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": stage2_completion}],
                    },
                ]
            )

        sample = {
            "schema_version": "open_r1.coldstart_sft.v2",
            "id": sample_id,
            "dataset_type": "composition",
            "problem_type": problem_type,
            "video_path": video_path,
            "video_uid": video_uid,
            "duration": float(duration),
            "gt_intervals": [gt_interval],
            "stage1_mode": decision,
            "stage1_interval": stage1_interval,
            "zoomin_interval": (
                [float(zoom_interval[0]), float(zoom_interval[1])]
                if zoom_interval
                else None
            ),
            "correct_answer": correct_answer,
            "messages": messages,
            "hindsight_trace": {
                "source": {
                    "segment_description": seg_desc,
                    "segment_idx": row.get("segment_idx"),
                    "size_bucket": row.get("size_bucket"),
                },
                "teacher_media": {
                    "stage1_video": s1_video,
                    "stage2_video": s2_video,
                    "audio_policy": audio_policy,
                    "stage2_audio_policy": (
                        "long_clip_audio_cap" if decision == "interval" else None
                    ),
                    "stage2_short_threshold_sec": stage2_short_threshold_sec,
                    "stage2_audio_max_sec": stage2_audio_max_sec,
                    "media_pipeline_mode": media_pipeline_mode,
                },
                "teacher_generation": {
                    "stage1_mode": decision,
                    "stage1_interval": zoom_interval,
                    "stage1_latency_s": round(t1 - t0, 3),
                    "stage2_latency_s": stage2_latency_s,
                    "gemini_model": gemini_model,
                    "pipeline": stage2_pipeline,
                },
            },
        }
        metadata = {
            "id": sample_id,
            "video_uid": video_uid,
            "dataset_type": "composition",
            "problem_type": problem_type,
            "stage1_mode": decision,
            "zoomin_interval": zoom_interval,
        }
        return BuildResult(sample_id, sample, metadata, None, None)
    except Exception as e:
        return BuildResult(sample_id, None, None, "runtime_error", str(e))


# ─────────────────────────────────────────────────────────────────────────────
# Anomaly process
# ─────────────────────────────────────────────────────────────────────────────


def process_anomaly(
    row: Dict[str, Any],
    *,
    media: "MediaSandbox",
    client_factory: "ThreadLocalClientFactory",
    audio_policy: str,
    media_pipeline_mode: str,
    stage1_interval_min_s: float,
    stage1_interval_max_s: float,
    stage2_short_threshold_sec: float,
    stage2_audio_max_sec: float,
    min_think_stage1: int,
    min_think_stage2: int,
    strict_teacher: bool,
    media_qc_enabled: bool,
    black_qc_enabled: bool,
    qc_black_sample_points: int,
    qc_black_yavg_threshold: float,
    qc_black_fail_ratio: float,
    qc_fail_writer: "StreamingJsonlWriter",
    gemini_model: str,
) -> BuildResult:
    sample_id = str(row.get("id", "")).strip()
    video_path = str(row.get("video_path", "")).strip()
    video_uid = stable_hash(video_path)

    try:
        if not video_path or not os.path.exists(video_path):
            return BuildResult(
                sample_id, None, None, "missing_video", f"video not found: {video_path}"
            )

        duration = float(row.get("duration", 0.0) or 0.0)
        if duration <= 0.0:
            duration = media.probe_duration(video_path)

        gt_type = str(row.get("anomaly_type", "audio_only"))
        gt_start = float(row.get("anomaly_start_time", 0.0))
        gt_end = float(row.get("anomaly_end_time", 0.0))
        gt_interval = clamp_interval([gt_start, gt_end], duration)

        question = ANOMALY_STUDENT_TASK

        # Decide stage1 mode: for anomaly, default is always interval (zoom for verification)
        stage1_mode_pref = "interval"
        suggested_interval = clamp_stage1_teacher_interval(
            gt_interval,
            duration,
            min_len_s=stage1_interval_min_s,
            max_len_s=stage1_interval_max_s,
        )

        s1_teacher_task = build_anomaly_teacher_task_s1(
            question=question,
            gt_type=gt_type,
            gt_interval=gt_interval,
            duration=duration,
            suggested_interval=suggested_interval,
            min_interval_s=stage1_interval_min_s,
            max_interval_s=stage1_interval_max_s,
            stage1_mode=stage1_mode_pref,
            stage2_short_threshold_sec=stage2_short_threshold_sec,
            stage2_audio_max_sec=stage2_audio_max_sec,
        )

        muted_full: Optional[str] = None
        if media_pipeline_mode == "muted_cache":
            muted_full = media.build_muted_full(
                video_uid=video_uid, src_path=video_path
            )

        s1_fps = effective_stage1_fps(duration)
        s1_video = media.build_stage1_lowq(
            video_uid=video_uid,
            src_path=video_path,
            muted_full_path=muted_full,
            fps=s1_fps,
            audio_policy=audio_policy,
        )

        if media_qc_enabled:
            s1_ok, s1_qc = media.run_basic_qc(
                video_path=s1_video, stage_name="stage1_lowq", require_audio=True
            )
            if not s1_ok:
                qc_fail_writer.write(
                    {
                        "sample_id": sample_id,
                        "error_code": "qc_failed_stage1_lowq",
                        "qc": s1_qc,
                    }
                )
                return BuildResult(
                    sample_id,
                    None,
                    None,
                    "qc_failed_stage1_lowq",
                    str(s1_qc.get("reason", "")),
                )
            if black_qc_enabled:
                s1_b_ok, s1_b_qc = media.run_black_frame_qc(
                    video_path=s1_video,
                    stage_name="stage1_lowq",
                    sample_points=qc_black_sample_points,
                    black_yavg_threshold=qc_black_yavg_threshold,
                    black_fail_ratio=qc_black_fail_ratio,
                )
                if not s1_b_ok:
                    qc_fail_writer.write(
                        {
                            "sample_id": sample_id,
                            "error_code": "qc_failed_stage1_blackframe",
                            "qc": s1_b_qc,
                        }
                    )
                    return BuildResult(
                        sample_id,
                        None,
                        None,
                        "qc_failed_stage1_blackframe",
                        str(s1_b_qc.get("reason", "")),
                    )

        c = client_factory.get()
        t0 = time.time()
        s1_obj = c.generate_json(
            video_path=s1_video,
            system_prompt=ANOMALY_TEACHER_SYS_STAGE1,
            user_prompt=s1_teacher_task,
        )
        t1 = time.time()

        think_s1 = str(s1_obj.get("think_stage1", "")).strip()
        decision = str(s1_obj.get("decision", "interval")).strip().lower()
        if decision not in {"interval", "answer"}:
            decision = "interval"

        raw_interval = s1_obj.get("interval")
        parsed_interval: Optional[List[float]] = None
        if isinstance(raw_interval, list) and len(raw_interval) >= 2:
            try:
                parsed_interval = [float(raw_interval[0]), float(raw_interval[1])]
            except Exception:
                pass

        zoom_interval: Optional[List[float]] = None
        if decision == "interval":
            zoom_interval = clamp_stage1_teacher_interval(
                parsed_interval or gt_interval,
                duration,
                min_len_s=stage1_interval_min_s,
                max_len_s=stage1_interval_max_s,
            )

        if len(think_s1) < min_think_stage1:
            if strict_teacher:
                return BuildResult(
                    sample_id, None, None, "short_think_stage1", f"len={len(think_s1)}"
                )
            think_s1 = "I scan the video globally for unusual audio or visual patterns and note suspicious time regions."

        if decision == "answer":
            answer_direct = str(s1_obj.get("answer_direct", "")).strip()
            if not answer_direct:
                answer_direct = format_anomaly_answer(gt_type, gt_interval)
            stage1_completion = format_answer_completion(think_s1, answer_direct)
            stage1_interval = None
        else:
            assert zoom_interval is not None
            stage1_completion = format_interval_completion(think_s1, zoom_interval)
            stage1_interval = [float(zoom_interval[0]), float(zoom_interval[1])]

        s2_video: Optional[str] = None
        s2_fps: Optional[float] = None
        stage2_completion: Optional[str] = None
        stage2_latency_s: Optional[float] = None

        if decision == "interval":
            assert zoom_interval is not None
            clip_len = max(0.1, float(zoom_interval[1] - zoom_interval[0]))
            s2_fps = effective_stage2_fps(clip_len)
            s2_video = media.build_stage2_clip(
                video_uid=video_uid,
                src_path=video_path,
                muted_full_path=muted_full,
                start=float(zoom_interval[0]),
                end=float(zoom_interval[1]),
                fps=s2_fps,
                audio_policy=audio_policy,
                stage2_short_threshold_sec=stage2_short_threshold_sec,
                stage2_audio_max_sec=stage2_audio_max_sec,
            )
            if media_qc_enabled:
                s2_ok, s2_qc = media.run_basic_qc(
                    video_path=s2_video, stage_name="stage2_clip", require_audio=True
                )
                if not s2_ok:
                    qc_fail_writer.write(
                        {
                            "sample_id": sample_id,
                            "error_code": "qc_failed_stage2_clip",
                            "qc": s2_qc,
                        }
                    )
                    return BuildResult(
                        sample_id,
                        None,
                        None,
                        "qc_failed_stage2_clip",
                        str(s2_qc.get("reason", "")),
                    )
                if black_qc_enabled:
                    s2_b_ok, s2_b_qc = media.run_black_frame_qc(
                        video_path=s2_video,
                        stage_name="stage2_clip",
                        sample_points=qc_black_sample_points,
                        black_yavg_threshold=qc_black_yavg_threshold,
                        black_fail_ratio=qc_black_fail_ratio,
                    )
                    if not s2_b_ok:
                        qc_fail_writer.write(
                            {
                                "sample_id": sample_id,
                                "error_code": "qc_failed_stage2_blackframe",
                                "qc": s2_b_qc,
                            }
                        )
                        return BuildResult(
                            sample_id,
                            None,
                            None,
                            "qc_failed_stage2_blackframe",
                            str(s2_b_qc.get("reason", "")),
                        )

            # Teacher Stage2
            s2_teacher_task = build_anomaly_teacher_task_s2(
                question=question,
                gt_type=gt_type,
                gt_interval=gt_interval,
                zoom_interval=zoom_interval,
                stage2_short_threshold_sec=stage2_short_threshold_sec,
                stage2_audio_max_sec=stage2_audio_max_sec,
            )
            s2_obj = c.generate_json_from_turns(
                system_prompt=ANOMALY_TEACHER_SYS_STAGE2,
                turns=[
                    {
                        "role": "user",
                        "parts": [
                            {"type": "video", "video": s1_video},
                            {"type": "text", "text": s1_teacher_task},
                        ],
                    },
                    {
                        "role": "assistant",
                        "parts": [{"type": "text", "text": stage1_completion}],
                    },
                    {
                        "role": "user",
                        "parts": [
                            {"type": "text", "text": s2_teacher_task},
                            {"type": "video", "video": s2_video},
                        ],
                    },
                ],
            )
            t2 = time.time()

            think_s2 = str(s2_obj.get("think_stage2", "")).strip()
            if len(think_s2) < min_think_stage2:
                if strict_teacher:
                    return BuildResult(
                        sample_id, None, None, "short_think_stage2", f"len={len(think_s2)}"
                    )
                think_s2 = "I compare the zoomed clip evidence with the global impression to determine anomaly type and bounds."

            final_answer_raw = str(s2_obj.get("final_answer", "")).strip()
            if not final_answer_raw:
                final_answer_raw = format_anomaly_answer(gt_type, gt_interval)
            stage2_completion = format_answer_completion(think_s2, final_answer_raw)
            stage2_latency_s = round(t2 - t1, 3)

        messages: List[Dict[str, Any]] = [
            {
                "role": "system",
                "content": [{"type": "text", "text": COMBINED_SYSTEM_PROMPT}],
            },
            {
                "role": "user",
                "content": build_stage1_user_content(video_path, ANOMALY_STUDENT_TASK, s1_fps),
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": stage1_completion}],
            },
        ]
        if decision == "interval":
            assert zoom_interval is not None
            assert s2_fps is not None
            assert stage2_completion is not None
            stage2_user_prompt = f"Zoom-in video clip [{zoom_interval[0]:.1f}, {zoom_interval[1]:.1f}] seconds:"
            messages.extend(
                [
                    {
                        "role": "user",
                        "content": build_stage2_user_content(
                            video_path, stage2_user_prompt, zoom_interval, s2_fps
                        ),
                    },
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": stage2_completion}],
                    },
                ]
            )

        sample = {
            "schema_version": "open_r1.coldstart_sft.v2",
            "id": sample_id,
            "dataset_type": "anomaly",
            "problem_type": "anomaly_detection",
            "video_path": video_path,
            "video_uid": video_uid,
            "duration": float(duration),
            "gt_intervals": [gt_interval],
            "stage1_mode": decision,
            "stage1_interval": stage1_interval,
            "zoomin_interval": (
                [float(zoom_interval[0]), float(zoom_interval[1])]
                if zoom_interval
                else None
            ),
            "anomaly_type": gt_type,
            "correct_answer": format_anomaly_answer(gt_type, gt_interval),
            "messages": messages,
            "hindsight_trace": {
                "source": {
                    "anomaly_type": gt_type,
                    "size_bucket": row.get("size_bucket"),
                    "main_video": row.get("main_video"),
                },
                "teacher_media": {
                    "stage1_video": s1_video,
                    "stage2_video": s2_video,
                    "audio_policy": audio_policy,
                    "stage2_audio_policy": (
                        "long_clip_audio_cap" if decision == "interval" else None
                    ),
                    "stage2_short_threshold_sec": stage2_short_threshold_sec,
                    "stage2_audio_max_sec": stage2_audio_max_sec,
                    "media_pipeline_mode": media_pipeline_mode,
                },
                "teacher_generation": {
                    "stage1_mode": decision,
                    "stage1_interval": zoom_interval,
                    "stage1_latency_s": round(t1 - t0, 3),
                    "stage2_latency_s": stage2_latency_s,
                    "gemini_model": gemini_model,
                    "pipeline": "self_curated_anomaly",
                },
            },
        }
        metadata = {
            "id": sample_id,
            "video_uid": video_uid,
            "dataset_type": "anomaly",
            "stage1_mode": decision,
            "zoomin_interval": zoom_interval,
        }
        return BuildResult(sample_id, sample, metadata, None, None)
    except Exception as e:
        return BuildResult(sample_id, None, None, "runtime_error", str(e))


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="self_curated 两阶段 hindsight SFT（composition + anomaly）"
    )
    p.add_argument(
        "--input_pool_jsonl",
        type=str,
        default="data_factory/sft-cot/output/self_curated_pool/self_curated_pool.jsonl",
    )
    p.add_argument(
        "--id_allowlist",
        type=str,
        default="",
        help="可选：仅处理此文件中的样本 id（每行可为纯 id 或含 id 字段的 JSON）",
    )
    p.add_argument(
        "--output_jsonl",
        type=str,
        default="data_factory/sft-cot/output/self_curated_hindsight/full.jsonl",
    )
    p.add_argument("--output_metadata_json", type=str, default=None)
    p.add_argument("--checkpoint_path", type=str, default=None)
    p.add_argument("--gemini_api_key", type=str, default=None)
    p.add_argument("--gemini_model", type=str, default="gemini-2.5-flash")
    p.add_argument(
        "--prompt_module",
        type=str,
        default=DEFAULT_PROMPT_MODULE,
        help="prompt 模块名（默认 self_curated_prompts，可切换 self_curated_scaled_prompts）",
    )
    p.add_argument(
        "--gemini_base_url",
        type=str,
        default=os.environ.get("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta"),
    )
    p.add_argument("--max_samples", type=int, default=0)
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--max_retries", type=int, default=3)
    p.add_argument("--retry_delay_s", type=float, default=2.0)
    p.add_argument("--gemini_max_output_tokens", type=int, default=1536)
    p.add_argument("--gemini_temperature", type=float, default=0.2)
    p.add_argument("--strict_teacher", action="store_true")
    p.add_argument(
        "--stage1_interval_min_s", type=float, default=STAGE1_INTERVAL_MIN_DEFAULT
    )
    p.add_argument(
        "--stage1_interval_max_s", type=float, default=STAGE1_INTERVAL_MAX_DEFAULT
    )
    p.add_argument(
        "--stage2_short_threshold_sec", type=float, default=STAGE2_SHORT_THRESHOLD_SEC
    )
    p.add_argument(
        "--stage2_audio_max_sec", type=float, default=STAGE2_AUDIO_MAX_SEC
    )
    p.add_argument("--min_think_stage1", type=int, default=40)
    p.add_argument("--min_think_stage2", type=int, default=60)
    p.add_argument("--ffmpeg_bin", type=str, default="ffmpeg")
    p.add_argument("--ffprobe_bin", type=str, default="ffprobe")
    p.add_argument(
        "--audio_policy",
        type=str,
        default=TEACHER_AUDIO_POLICY_TRIM,
        choices=TEACHER_AUDIO_POLICIES,
    )
    p.add_argument(
        "--media_pipeline_mode",
        type=str,
        default="direct",
        choices=["direct", "muted_cache"],
    )
    p.add_argument("--ffmpeg_preset", type=str, default="ultrafast")
    p.add_argument("--ffmpeg_threads", type=int, default=0)
    p.add_argument(
        "--sandbox_cache_dir",
        type=str,
        default="data_factory/sft-cot/output/self_curated_hindsight/sandbox_cache",
    )
    p.add_argument("--disable_media_qc", action="store_true")
    p.add_argument("--qc_fail_jsonl", type=str, default=None)
    p.add_argument("--disable_black_frame_qc", action="store_true")
    p.add_argument("--qc_black_sample_points", type=int, default=3)
    p.add_argument("--qc_black_yavg_threshold", type=float, default=8.0)
    p.add_argument("--qc_black_fail_ratio", type=float, default=1.0)
    return p.parse_args()


def main() -> int:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    run_start_ts = time.time()
    args = parse_args()

    try:
        loaded_prompt_module = apply_prompt_module_constants(args.prompt_module)
    except Exception as e:
        print(f"[ERROR] Failed to load prompt module '{args.prompt_module}': {e}")
        return 1
    print(f"[INFO] Loaded prompt module: {loaded_prompt_module}")

    api_key = args.gemini_api_key or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        print("[ERROR] Please provide --gemini_api_key or set GEMINI_API_KEY")
        return 1

    rows = list(iter_jsonl(Path(args.input_pool_jsonl)))
    allowlist_ids = load_allowlist_ids(args.id_allowlist)
    if allowlist_ids is not None:
        rows = [r for r in rows if str(r.get("id", "")).strip() in allowlist_ids]
        print(
            f"[INFO] Applied id allowlist: {len(allowlist_ids)} ids, kept rows: {len(rows)}"
        )
    if args.max_samples > 0:
        rows = rows[: int(args.max_samples)]
    print(f"[INFO] Loaded pool rows: {len(rows)}")

    out_path = Path(args.output_jsonl)
    ensure_parent(out_path)
    ckpt_path = args.checkpoint_path or (str(out_path) + ".checkpoint.json")
    ckpt = RunCheckpoint(ckpt_path)
    ckpt.load()

    existing_ids = extract_jsonl_ids(out_path)
    if existing_ids:
        ckpt.completed |= existing_ids

    metadata_path = args.output_metadata_json or str(
        out_path.with_suffix(out_path.suffix + ".metadata.ndjson")
    )
    writers = StreamingWriters(
        data_jsonl_path=str(out_path), metadata_json_path=metadata_path
    )
    qc_fail_path = args.qc_fail_jsonl or str(
        out_path.with_suffix(out_path.suffix + ".qc_failed.ndjson")
    )
    qc_fail_writer = StreamingJsonlWriter(qc_fail_path)
    media_qc_enabled = not bool(args.disable_media_qc)
    black_qc_enabled = not bool(args.disable_black_frame_qc)

    media = MediaSandbox(
        cache_dir=args.sandbox_cache_dir,
        ffmpeg_bin=args.ffmpeg_bin,
        ffprobe_bin=args.ffprobe_bin,
        ffmpeg_preset=args.ffmpeg_preset,
        ffmpeg_threads=int(args.ffmpeg_threads),
    )

    client_factory = ThreadLocalClientFactory(
        api_key=api_key,
        model=args.gemini_model,
        base_url=args.gemini_base_url,
        max_retries=int(args.max_retries),
        retry_delay_s=float(args.retry_delay_s),
        max_output_tokens=int(args.gemini_max_output_tokens),
        temperature=float(args.gemini_temperature),
    )

    pending: List[Dict[str, Any]] = []
    for row in rows:
        sid = str(row.get("id", "")).strip()
        if not sid:
            continue
        if sid in ckpt.completed:
            ckpt.mark_skipped()
            continue
        pending.append(row)

    print(f"[INFO] Pending rows: {len(pending)}")

    shared_kwargs = dict(
        media=media,
        client_factory=client_factory,
        audio_policy=str(args.audio_policy).strip().lower(),
        media_pipeline_mode=str(args.media_pipeline_mode).strip().lower(),
        stage1_interval_min_s=float(args.stage1_interval_min_s),
        stage1_interval_max_s=float(args.stage1_interval_max_s),
        stage2_short_threshold_sec=max(0.0, float(args.stage2_short_threshold_sec)),
        stage2_audio_max_sec=max(0.0, float(args.stage2_audio_max_sec)),
        min_think_stage1=int(args.min_think_stage1),
        min_think_stage2=int(args.min_think_stage2),
        strict_teacher=bool(args.strict_teacher),
        media_qc_enabled=media_qc_enabled,
        black_qc_enabled=black_qc_enabled,
        qc_black_sample_points=int(args.qc_black_sample_points),
        qc_black_yavg_threshold=float(args.qc_black_yavg_threshold),
        qc_black_fail_ratio=float(args.qc_black_fail_ratio),
        qc_fail_writer=qc_fail_writer,
        gemini_model=args.gemini_model,
    )

    def process_one(row: Dict[str, Any]) -> BuildResult:
        dt = str(row.get("dataset_type", "")).strip().lower()
        if dt == "composition":
            return process_composition(row, **shared_kwargs)
        elif dt == "anomaly":
            return process_anomaly(row, **shared_kwargs)
        else:
            return BuildResult(
                str(row.get("id", "")),
                None,
                None,
                "unknown_dataset_type",
                f"dataset_type={dt}",
            )

    pool = (
        ThreadPoolExecutor(max_workers=max(1, int(args.concurrency)))
        if int(args.concurrency) > 1
        else None
    )
    run_processed = 0
    run_succeeded = 0
    run_failed = 0
    total_pending = len(pending)

    def handle_result(result: BuildResult) -> None:
        nonlocal run_processed, run_succeeded, run_failed
        run_processed += 1
        if result.sample is not None:
            writers.write(result.sample, result.metadata)
            ckpt.mark_completed(result.sample_id)
            run_succeeded += 1
        else:
            ckpt.mark_failed(
                result.sample_id,
                result.error_code or "unknown",
                result.error_message or "",
            )
            run_failed += 1
            print(
                f"[FAIL] sample_id={result.sample_id} code={result.error_code or 'unknown'} "
                f"message={result.error_message or ''}",
                flush=True,
            )
        if run_processed <= 3 or run_processed % 25 == 0 or result.sample is None:
            print(
                f"[PROGRESS] run_processed={run_processed}/{total_pending} "
                f"run_succeeded={run_succeeded} run_failed={run_failed} "
                f"ckpt_completed={len(ckpt.completed)} ckpt_failed={len(ckpt.failed)}",
                flush=True,
            )
        ckpt.save()

    try:
        if pool is None:
            for row in pending:
                result = process_one(row)
                handle_result(result)
        else:
            futures = {pool.submit(process_one, row): row for row in pending}
            for fut in as_completed(futures):
                result = fut.result()
                handle_result(result)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
        writers.close()
        qc_fail_writer.close()

    print("[DONE] self_curated build completed")
    print(f"[OUT] output_jsonl={args.output_jsonl}")
    print(f"[STATS] {json.dumps(ckpt.stats, ensure_ascii=False)}")
    print(f"[STATS] total_elapsed_s={round(time.time() - run_start_ts, 3)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
