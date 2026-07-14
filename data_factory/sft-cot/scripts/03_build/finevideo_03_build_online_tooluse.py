#!/usr/bin/env python3
"""
Purpose: Build online two-stage tool-use SFT trajectories (Gemini teacher, autonomously decides whether to zoom) based on the FineVideo QA pool.

Main logic:
- Read the QA-level pool and use a sandbox to generate the stage1 low-quality global video, then call Gemini to produce a decision (answer/interval)
- decision=answer yields 3-turn; decision=interval builds a stage2 zoom clip and yields 5-turn
- Stream-write full.jsonl/metadata/checkpoint; failures go to parse_reject.ndjson

Input:
- --pool: QA-level pool jsonl (contains qa_id/video_path/question/answer)
- --output_dir: Output directory
- --gemini_api_key: Gemini API key (or env var GEMINI_API_KEY)

Output:
- [full.jsonl]: Two-stage tool-use training samples (mixed 3-turn/5-turn)
- [metadata.ndjson]: Runtime metadata
- [checkpoint.json]: Checkpoint and statistics
- [parse_reject.ndjson]: Rejection reasons
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _load_cgbench_module() -> Any:
    path = (
        Path(__file__).resolve().parent / "cgbench_03_build.py"
    )
    spec = importlib.util.spec_from_file_location("cgbench_two_stage_shared", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load shared cgbench module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_CG = _load_cgbench_module()

COMBINED_SYSTEM_PROMPT = _CG.COMBINED_SYSTEM_PROMPT
FAST_VIDEO_MAX_PIXELS = _CG.FAST_VIDEO_MAX_PIXELS
SLOW_VIDEO_MAX_PIXELS = _CG.SLOW_VIDEO_MAX_PIXELS
FAST_MAX_FRAMES = _CG.FAST_MAX_FRAMES
SLOW_MAX_FRAMES = _CG.SLOW_MAX_FRAMES
FAST_RESIZED = _CG.FAST_RESIZED
SLOW_RESIZED = _CG.SLOW_RESIZED
TEACHER_AUDIO_POLICY_TRIM = _CG.TEACHER_AUDIO_POLICY_TRIM
TEACHER_AUDIO_POLICY_KEEP = _CG.TEACHER_AUDIO_POLICY_KEEP
TEACHER_AUDIO_POLICIES = _CG.TEACHER_AUDIO_POLICIES

parse_json_object = _CG.parse_json_object
format_interval_completion = _CG.format_interval_completion
format_answer_completion = _CG.format_answer_completion
effective_stage1_fps = _CG.effective_stage1_fps
effective_stage2_fps = _CG.effective_stage2_fps
clamp_stage1_teacher_interval = _CG.clamp_stage1_teacher_interval

RunCheckpoint = _CG.RunCheckpoint
StreamingWriters = _CG.StreamingWriters
StreamingJsonlWriter = _CG.StreamingJsonlWriter
MediaSandbox = _CG.MediaSandbox
ThreadLocalClientFactory = _CG.ThreadLocalClientFactory


ONLINE_STAGE1_SYSTEM_PROMPT = (
    "You are an online video reasoning teacher.\n"
    "Stage-1 receives a low-quality global overview and must decide whether zoom is needed.\n"
    "Output exactly one JSON object with keys: think_stage1, decision, interval, answer.\n"
    "Constraints:\n"
    "- decision must be 'interval' or 'answer'.\n"
    "- If decision='interval', interval must be [start, end] in seconds and end > start.\n"
    "- If decision='answer', answer must be a concise phrase or sentence.\n"
    "- Keep reasoning evidence-grounded and do not output markdown/code fences.\n"
)

ONLINE_STAGE2_SYSTEM_PROMPT = (
    "You are an online video reasoning teacher.\n"
    "Stage-2 receives a zoom clip tool return and must provide final answer.\n"
    "Output exactly one JSON object with keys: think_stage2, answer.\n"
    "Constraints:\n"
    "- answer must be a concise phrase or sentence.\n"
    "- Keep reasoning evidence-grounded and do not output markdown/code fences.\n"
)


@dataclass
class BuildConfig:
    min_think_stage1: int
    min_think_stage2: int
    stage1_interval_min_s: float
    stage1_interval_max_s: float
    strict_teacher: bool
    stage2_input_template: str
    teacher_prompt_style: str
    media_qc_enabled: bool
    black_qc_enabled: bool
    audio_policy: str
    media_pipeline_mode: str
    gemini_model: str


@dataclass
class BuildResult:
    sample_id: str
    sample: Optional[Dict[str, Any]]
    metadata: Optional[Dict[str, Any]]
    rejects: List[Dict[str, Any]]
    error_code: Optional[str]
    error_message: Optional[str]


def build_stage1_prompt(
    *, question_text: str, duration: float, min_interval_s: float, max_interval_s: float
) -> str:
    return (
        "ONLINE TEACHER MODE (Stage-1 global skim with optional zoom decision).\n"
        "You only have the low-quality full-video overview and the user question.\n"
        "Choose decision='interval' when additional localized evidence is needed; otherwise answer directly.\n"
        "Zoom-in is encouraged when uncertain, but not mandatory.\n\n"
        f"Question:\n{question_text.strip()}\n\n"
        f"Video duration: {float(duration):.1f} seconds\n"
        f"If using interval, target interval length should be {float(min_interval_s):.0f}-{float(max_interval_s):.0f} seconds.\n\n"
        "Return JSON only:\n"
        '{"think_stage1":"...","decision":"interval|answer","interval":[s,e],"answer":"..."}'
    )


def build_stage2_turn_prompt(*, question_text: str, zoom_interval: List[float]) -> str:
    return (
        "ONLINE TEACHER MODE (Stage-2 zoom verification).\n"
        "Continue from prior turns and use the zoom clip as tool-return evidence.\n\n"
        f"Question:\n{question_text.strip()}\n\n"
        f"Zoom interval: [{float(zoom_interval[0]):.1f}, {float(zoom_interval[1]):.1f}]\n\n"
        "Return JSON only:\n"
        '{"think_stage2":"...","answer":"..."}'
    )


def build_stage1_user_content(
    video_path: str, question_text: str, fps: float
) -> List[Dict[str, Any]]:
    return [
        {
            "type": "video",
            "video": video_path,
            "fps": float(fps),
            "max_pixels": int(FAST_VIDEO_MAX_PIXELS),
            "min_pixels": int(FAST_VIDEO_MAX_PIXELS),
            "max_frames": int(FAST_MAX_FRAMES),
            "resized_height": int(FAST_RESIZED),
            "resized_width": int(FAST_RESIZED),
        },
        {"type": "text", "text": question_text.strip()},
    ]


def build_stage2_user_content(
    video_path: str, zoom_interval: List[float], fps: float
) -> List[Dict[str, Any]]:
    return [
        {
            "type": "video",
            "video": video_path,
            "video_start": float(zoom_interval[0]),
            "video_end": float(zoom_interval[1]),
            "fps": float(fps),
            "max_pixels": int(SLOW_VIDEO_MAX_PIXELS),
            "min_pixels": int(SLOW_VIDEO_MAX_PIXELS),
            "max_frames": int(SLOW_MAX_FRAMES),
            "resized_height": int(SLOW_RESIZED),
            "resized_width": int(SLOW_RESIZED),
        },
        {
            "type": "text",
            "text": f"Zoom-in video clip [{float(zoom_interval[0]):.1f}, {float(zoom_interval[1]):.1f}] seconds:",
        },
    ]


def _extract_question_text(row: Dict[str, Any]) -> str:
    return str(row.get("question") or "").strip()


def _extract_duration(row: Dict[str, Any], media: Any, video_path: str) -> float:
    duration = float(row.get("duration_seconds") or row.get("duration") or 0.0)
    if duration > 0.0:
        return duration
    return float(media.probe_duration(video_path))


def _build_sample_id(qa_id: str) -> str:
    return f"finevideo_tooluse:{qa_id}"


def process_one_row(
    *,
    row: Dict[str, Any],
    client_factory: Any,
    media: Any,
    cfg: BuildConfig,
) -> BuildResult:
    qa_id = str(row.get("qa_id") or "").strip()
    sample_id = _build_sample_id(qa_id or "missing")
    video_path = str(row.get("video_path") or "").strip()
    question = _extract_question_text(row)
    gt_answer = str(row.get("answer") or "").strip()
    rejects: List[Dict[str, Any]] = []

    if not qa_id or not video_path or not question:
        return BuildResult(
            sample_id=sample_id,
            sample=None,
            metadata=None,
            rejects=rejects,
            error_code="missing_fields",
            error_message="qa_id/video_path/question required",
        )
    if not os.path.exists(video_path):
        return BuildResult(
            sample_id=sample_id,
            sample=None,
            metadata=None,
            rejects=rejects,
            error_code="missing_video",
            error_message=f"video not found: {video_path}",
        )

    try:
        duration = _extract_duration(row, media, video_path)
    except Exception as exc:
        return BuildResult(
            sample_id=sample_id,
            sample=None,
            metadata=None,
            rejects=rejects,
            error_code="probe_duration_failed",
            error_message=str(exc)[:600],
        )

    s1_prompt = build_stage1_prompt(
        question_text=question,
        duration=duration,
        min_interval_s=cfg.stage1_interval_min_s,
        max_interval_s=cfg.stage1_interval_max_s,
    )

    try:
        video_uid = str(row.get("video_id") or qa_id).strip() or qa_id
        muted_full = None
        if cfg.media_pipeline_mode == "muted_cache":
            muted_full = media.build_muted_full(
                video_uid=video_uid, src_path=video_path
            )

        s1_fps = effective_stage1_fps(duration)
        s1_video = media.build_stage1_lowq(
            video_uid=video_uid,
            src_path=video_path,
            muted_full_path=muted_full,
            fps=s1_fps,
            audio_policy=cfg.audio_policy,
        )

        if cfg.media_qc_enabled:
            s1_ok, s1_qc = media.run_basic_qc(
                video_path=s1_video, stage_name="stage1_lowq", require_audio=True
            )
            if not s1_ok:
                return BuildResult(
                    sample_id=sample_id,
                    sample=None,
                    metadata=None,
                    rejects=rejects,
                    error_code="qc_failed_stage1_lowq",
                    error_message=str(s1_qc.get("reason", "stage1_qc_failed"))[:600],
                )
            if cfg.black_qc_enabled:
                s1_black_ok, s1_black_qc = media.run_black_frame_qc(
                    video_path=s1_video,
                    stage_name="stage1_lowq",
                    sample_points=3,
                    black_yavg_threshold=8.0,
                    black_fail_ratio=1.0,
                )
                if not s1_black_ok:
                    return BuildResult(
                        sample_id=sample_id,
                        sample=None,
                        metadata=None,
                        rejects=rejects,
                        error_code="qc_failed_stage1_blackframe",
                        error_message=str(
                            s1_black_qc.get("reason", "stage1_blackframe_qc_failed")
                        )[:600],
                    )

        client = client_factory.get()
        t0 = time.time()
        s1_obj = client.generate_json(
            video_path=s1_video,
            system_prompt=ONLINE_STAGE1_SYSTEM_PROMPT,
            user_prompt=s1_prompt,
        )
        t1 = time.time()

        think_stage1 = str(s1_obj.get("think_stage1") or "").strip()
        decision = str(s1_obj.get("decision") or "interval").strip().lower()
        if decision not in {"answer", "interval"}:
            decision = "interval"
        answer_stage1 = str(s1_obj.get("answer") or "").strip()

        if len(think_stage1) < int(cfg.min_think_stage1):
            rejects.append(
                {
                    "sample_id": sample_id,
                    "qa_id": qa_id,
                    "reason": "short_think_stage1",
                    "think_chars": len(think_stage1),
                }
            )
            return BuildResult(
                sample_id=sample_id,
                sample=None,
                metadata=None,
                rejects=rejects,
                error_code="short_think_stage1",
                error_message=f"stage1 think too short: {len(think_stage1)}",
            )

        raw_interval = s1_obj.get("interval")
        parsed_interval: Optional[List[float]] = None
        if isinstance(raw_interval, list) and len(raw_interval) >= 2:
            try:
                parsed_interval = [float(raw_interval[0]), float(raw_interval[1])]
            except Exception:
                parsed_interval = None

        if decision == "answer":
            if not answer_stage1:
                return BuildResult(
                    sample_id=sample_id,
                    sample=None,
                    metadata=None,
                    rejects=rejects,
                    error_code="empty_answer_stage1",
                    error_message="decision=answer but stage1 answer is empty",
                )

            stage1_completion = format_answer_completion(think_stage1, answer_stage1)
            sample = {
                "schema_version": "open_r1.coldstart_sft.v2",
                "id": sample_id,
                "dataset_type": "finevideo_online_tooluse",
                "problem_type": "open_ended",
                "video_path": video_path,
                "video_uid": video_uid,
                "duration": float(duration),
                "qa_id": qa_id,
                "correct_answer": gt_answer,
                "stage1_mode": "answer",
                "zoomin_interval": None,
                "messages": [
                    {
                        "role": "system",
                        "content": [{"type": "text", "text": COMBINED_SYSTEM_PROMPT}],
                    },
                    {
                        "role": "user",
                        "content": build_stage1_user_content(
                            video_path, question, s1_fps
                        ),
                    },
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": stage1_completion}],
                    },
                ],
                "hindsight_trace": {
                    "source": {
                        "qa_id": qa_id,
                        "video_id": row.get("video_id"),
                        "source_sample_index": row.get("source_sample_index"),
                        "source_qa_index": row.get("source_qa_index"),
                    },
                    "teacher_generation": {
                        "mode": "online_tooluse",
                        "gemini_model": cfg.gemini_model,
                        "stage1_latency_s": round(t1 - t0, 3),
                        "stage1_mode": "answer",
                    },
                },
            }
            metadata = {
                "id": sample_id,
                "qa_id": qa_id,
                "stage1_mode": "answer",
                "teacher_prompt_style": cfg.teacher_prompt_style,
            }
            return BuildResult(
                sample_id=sample_id,
                sample=sample,
                metadata=metadata,
                rejects=rejects,
                error_code=None,
                error_message=None,
            )

        if parsed_interval is None:
            return BuildResult(
                sample_id=sample_id,
                sample=None,
                metadata=None,
                rejects=rejects,
                error_code="invalid_interval_stage1",
                error_message="decision=interval but interval is invalid",
            )

        zoom_interval = clamp_stage1_teacher_interval(
            parsed_interval,
            duration,
            min_len_s=float(cfg.stage1_interval_min_s),
            max_len_s=float(cfg.stage1_interval_max_s),
        )
        stage1_completion = format_interval_completion(think_stage1, zoom_interval)

        clip_len = max(0.1, float(zoom_interval[1] - zoom_interval[0]))
        s2_fps = effective_stage2_fps(clip_len)
        s2_video = media.build_stage2_clip(
            video_uid=video_uid,
            src_path=video_path,
            muted_full_path=muted_full,
            start=float(zoom_interval[0]),
            end=float(zoom_interval[1]),
            fps=s2_fps,
            audio_policy=cfg.audio_policy,
        )
        if cfg.media_qc_enabled:
            s2_ok, s2_qc = media.run_basic_qc(
                video_path=s2_video, stage_name="stage2_clip", require_audio=True
            )
            if not s2_ok:
                return BuildResult(
                    sample_id=sample_id,
                    sample=None,
                    metadata=None,
                    rejects=rejects,
                    error_code="qc_failed_stage2_clip",
                    error_message=str(s2_qc.get("reason", "stage2_qc_failed"))[:600],
                )

        s2_prompt = build_stage2_turn_prompt(
            question_text=question,
            zoom_interval=zoom_interval,
        )

        if str(cfg.stage2_input_template).strip().lower() == "trajectory":
            s2_obj = client.generate_json_from_turns(
                system_prompt=ONLINE_STAGE2_SYSTEM_PROMPT,
                turns=[
                    {
                        "role": "user",
                        "parts": [
                            {"type": "video", "video": s1_video},
                            {"type": "text", "text": s1_prompt},
                        ],
                    },
                    {
                        "role": "assistant",
                        "parts": [{"type": "text", "text": stage1_completion}],
                    },
                    {
                        "role": "user",
                        "parts": [
                            {"type": "text", "text": s2_prompt},
                            {"type": "video", "video": s2_video},
                        ],
                    },
                ],
            )
        else:
            s2_obj = client.generate_json(
                video_path=s2_video,
                system_prompt=ONLINE_STAGE2_SYSTEM_PROMPT,
                user_prompt=s2_prompt,
            )
        t2 = time.time()

        think_stage2 = str(s2_obj.get("think_stage2") or "").strip()
        answer_stage2 = str(s2_obj.get("answer") or "").strip()
        if len(think_stage2) < int(cfg.min_think_stage2):
            rejects.append(
                {
                    "sample_id": sample_id,
                    "qa_id": qa_id,
                    "reason": "short_think_stage2",
                    "think_chars": len(think_stage2),
                }
            )
            return BuildResult(
                sample_id=sample_id,
                sample=None,
                metadata=None,
                rejects=rejects,
                error_code="short_think_stage2",
                error_message=f"stage2 think too short: {len(think_stage2)}",
            )
        if not answer_stage2:
            return BuildResult(
                sample_id=sample_id,
                sample=None,
                metadata=None,
                rejects=rejects,
                error_code="empty_answer_stage2",
                error_message="stage2 answer is empty",
            )

        stage2_completion = format_answer_completion(think_stage2, answer_stage2)
        sample = {
            "schema_version": "open_r1.coldstart_sft.v2",
            "id": sample_id,
            "dataset_type": "finevideo_online_tooluse",
            "problem_type": "open_ended",
            "video_path": video_path,
            "video_uid": video_uid,
            "duration": float(duration),
            "qa_id": qa_id,
            "correct_answer": gt_answer,
            "stage1_mode": "interval",
            "zoomin_interval": [float(zoom_interval[0]), float(zoom_interval[1])],
            "messages": [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": COMBINED_SYSTEM_PROMPT}],
                },
                {
                    "role": "user",
                    "content": build_stage1_user_content(video_path, question, s1_fps),
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": stage1_completion}],
                },
                {
                    "role": "user",
                    "content": build_stage2_user_content(
                        video_path, zoom_interval, s2_fps
                    ),
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": stage2_completion}],
                },
            ],
            "hindsight_trace": {
                "source": {
                    "qa_id": qa_id,
                    "video_id": row.get("video_id"),
                    "source_sample_index": row.get("source_sample_index"),
                    "source_qa_index": row.get("source_qa_index"),
                },
                "teacher_media": {
                    "stage1_video": s1_video,
                    "stage2_video": s2_video,
                    "audio_policy": cfg.audio_policy,
                    "media_pipeline_mode": cfg.media_pipeline_mode,
                },
                "teacher_generation": {
                    "mode": "online_tooluse",
                    "gemini_model": cfg.gemini_model,
                    "stage1_mode": "interval",
                    "stage1_interval": [
                        float(zoom_interval[0]),
                        float(zoom_interval[1]),
                    ],
                    "stage1_latency_s": round(t1 - t0, 3),
                    "stage2_latency_s": round(t2 - t1, 3),
                    "stage2_input_template": cfg.stage2_input_template,
                },
            },
        }
        metadata = {
            "id": sample_id,
            "qa_id": qa_id,
            "stage1_mode": "interval",
            "zoomin_interval": [float(zoom_interval[0]), float(zoom_interval[1])],
            "teacher_prompt_style": cfg.teacher_prompt_style,
            "stage2_input_template": cfg.stage2_input_template,
        }
        return BuildResult(
            sample_id=sample_id,
            sample=sample,
            metadata=metadata,
            rejects=rejects,
            error_code=None,
            error_message=None,
        )
    except Exception as exc:
        return BuildResult(
            sample_id=sample_id,
            sample=None,
            metadata=None,
            rejects=rejects,
            error_code="runtime_error",
            error_message=str(exc)[:1200],
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="FineVideo two-stage online tool-use builder (answer/interval decision)"
    )
    parser.add_argument("--pool", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--gemini_api_key", default=None)
    parser.add_argument("--gemini_model", default="gemini-2.5-flash")
    parser.add_argument(
        "--gemini_base_url",
        default=os.environ.get("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta"),
    )
    parser.add_argument("--gemini_max_output_tokens", type=int, default=1536)
    parser.add_argument("--gemini_temperature", type=float, default=0.2)
    parser.add_argument("--gemini_max_retries", type=int, default=3)
    parser.add_argument("--gemini_retry_delay_s", type=float, default=2.0)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--min_think_stage1", type=int, default=40)
    parser.add_argument("--min_think_stage2", type=int, default=60)
    parser.add_argument("--strict_teacher", action="store_true")
    parser.add_argument("--checkpoint_save_every", type=int, default=10)
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--stage2_input_template", default="trajectory")
    parser.add_argument("--teacher_prompt_style", default="online_tooluse")
    parser.add_argument("--stage1_interval_min_s", type=float, default=10.0)
    parser.add_argument("--stage1_interval_max_s", type=float, default=300.0)
    parser.add_argument("--audio_policy", default=TEACHER_AUDIO_POLICY_KEEP)
    parser.add_argument("--media_pipeline_mode", default="direct")
    parser.add_argument("--ffmpeg_bin", default="ffmpeg")
    parser.add_argument("--ffprobe_bin", default="ffprobe")
    parser.add_argument("--ffmpeg_preset", default="ultrafast")
    parser.add_argument("--ffmpeg_threads", type=int, default=0)
    parser.add_argument("--sandbox_cache_dir", default=None)
    parser.add_argument("--disable_media_qc", action="store_true")
    parser.add_argument("--disable_black_frame_qc", action="store_true")
    args = parser.parse_args()

    api_key = args.gemini_api_key or os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        print("ERROR: --gemini_api_key or GEMINI_API_KEY required", file=sys.stderr)
        return 1

    if args.audio_policy not in TEACHER_AUDIO_POLICIES:
        print(f"ERROR: unsupported audio_policy: {args.audio_policy}", file=sys.stderr)
        return 1

    pool_path = Path(args.pool)
    if not pool_path.exists():
        print(f"ERROR: pool not found: {pool_path}", file=sys.stderr)
        return 1

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    full_jsonl = output_dir / "full.jsonl"
    metadata_ndjson = output_dir / "metadata.ndjson"
    checkpoint_path = output_dir / "checkpoint.json"
    parse_reject_path = output_dir / "parse_reject.ndjson"
    sandbox_cache_dir = (
        Path(args.sandbox_cache_dir)
        if args.sandbox_cache_dir
        else output_dir / "sandbox_cache"
    )

    pool: List[Dict[str, Any]] = []
    with pool_path.open("r", encoding="utf-8") as fin:
        for line in fin:
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if isinstance(obj, dict):
                pool.append(obj)

    ckpt = RunCheckpoint(str(checkpoint_path))
    ckpt.load()

    def row_sample_id(row: Dict[str, Any]) -> str:
        qa_id = str(row.get("qa_id") or "").strip()
        return _build_sample_id(qa_id or "missing")

    pending: List[Dict[str, Any]] = []
    for row in pool:
        sid = row_sample_id(row)
        if sid in ckpt.completed:
            ckpt.mark_skipped()
            continue
        pending.append(row)
        if int(args.max_samples) > 0 and len(pending) >= int(args.max_samples):
            break

    print(f"Pool={len(pool)} pending={len(pending)} completed={len(ckpt.completed)}")
    if not pending:
        ckpt.save()
        print("Nothing to do.")
        return 0

    writers = StreamingWriters(
        data_jsonl_path=str(full_jsonl), metadata_json_path=str(metadata_ndjson)
    )
    reject_writer = StreamingJsonlWriter(str(parse_reject_path))

    media = MediaSandbox(
        cache_dir=str(sandbox_cache_dir),
        ffmpeg_bin=str(args.ffmpeg_bin),
        ffprobe_bin=str(args.ffprobe_bin),
        ffmpeg_preset=str(args.ffmpeg_preset),
        ffmpeg_threads=int(args.ffmpeg_threads),
    )
    client_factory = ThreadLocalClientFactory(
        api_key=api_key,
        model=str(args.gemini_model),
        base_url=os.environ.get("GEMINI_BASE_URL", args.gemini_base_url),
        max_retries=int(args.gemini_max_retries),
        retry_delay_s=float(args.gemini_retry_delay_s),
        max_output_tokens=int(args.gemini_max_output_tokens),
        temperature=float(args.gemini_temperature),
    )

    cfg = BuildConfig(
        min_think_stage1=max(1, int(args.min_think_stage1)),
        min_think_stage2=max(1, int(args.min_think_stage2)),
        stage1_interval_min_s=max(0.1, float(args.stage1_interval_min_s)),
        stage1_interval_max_s=max(0.1, float(args.stage1_interval_max_s)),
        strict_teacher=bool(args.strict_teacher),
        stage2_input_template=str(args.stage2_input_template),
        teacher_prompt_style=str(args.teacher_prompt_style),
        media_qc_enabled=not bool(args.disable_media_qc),
        black_qc_enabled=not bool(args.disable_black_frame_qc),
        audio_policy=str(args.audio_policy),
        media_pipeline_mode=str(args.media_pipeline_mode),
        gemini_model=str(args.gemini_model),
    )

    lock = threading.Lock()
    processed_since_save = 0
    save_every = max(1, int(args.checkpoint_save_every))

    def worker(row: Dict[str, Any]) -> None:
        nonlocal processed_since_save
        result = process_one_row(
            row=row,
            client_factory=client_factory,
            media=media,
            cfg=cfg,
        )
        with lock:
            for r in result.rejects:
                reject_writer.write(r)
            if result.sample is not None:
                writers.write(result.sample, result.metadata)
                ckpt.mark_completed(result.sample_id)
            else:
                ckpt.mark_failed(
                    result.sample_id,
                    result.error_code or "runtime_error",
                    result.error_message or "unknown",
                )
            processed_since_save += 1
            if processed_since_save >= save_every:
                ckpt.save()
                processed_since_save = 0

    try:
        conc = max(1, int(args.concurrency))
        if conc == 1:
            for row in pending:
                worker(row)
        else:
            with ThreadPoolExecutor(max_workers=conc) as pool_ex:
                futs = [pool_ex.submit(worker, row) for row in pending]
                for _ in as_completed(futs):
                    pass
    finally:
        ckpt.save()
        writers.close()
        reject_writer.close()

    print(
        json.dumps(
            {"status": "ok", "output_dir": str(output_dir), "stats": ckpt.stats},
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
