#!/usr/bin/env python3
"""
Purpose: Build two-stage hindsight SFT trajectories (Gemini teacher, two real calls) based on the CG-Bench balanced pool.

Main logic:
- Read the balanced pool JSONL and run Stage1 (global low-quality) + Stage2 (zoom clip) Gemini calls per sample
- Preprocess teacher-input media with ffmpeg: hard-mute audio after 300s, and per-stage resolution and framerate budgets
- Generate unified 3/5-turn conversation samples (open_r1.coldstart_sft.v2) and stream-write dataset/metadata
- Supports checkpoint resume, concurrency, retry, and failure-record separation

Input:
- --input_pool_jsonl: Output JSONL from 10_pool/cgbench_prepare_balanced_pool.py
- --output_jsonl: Training sample output JSONL (append-only)
- --output_metadata_json: Sample metadata NDJSON (append-only)
- --checkpoint_path: Checkpoint file (separated from training data)
- --gemini_api_key/--gemini_model/--gemini_base_url: Gemini access parameters
- --ffmpeg_bin: ffmpeg executable path
- --audio_policy: Audio policy (trim_audio_after_300s / keep_original_audio)
- --media_pipeline_mode: Media processing mode (direct / muted_cache)
- --ffmpeg_preset/--ffmpeg_threads: Transcoding speed parameters

Output:
- [output_jsonl]: Two-stage SFT samples (training samples only)
- [output_metadata_json]: Runtime metadata (sample-level info only)
- [checkpoint_path]: Checkpoint state and failure records
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


# -----------------------------------------------------------------------------
# Two-stage constants (fallback-safe)
# -----------------------------------------------------------------------------

try:
    from two_stage.constants import COMBINED_SYSTEM_PROMPT  # type: ignore
    from two_stage.constants import FAST_MAX_FRAMES, FAST_VIDEO_MAX_PIXELS  # type: ignore
    from two_stage.constants import SLOW_MAX_FRAMES, SLOW_VIDEO_MAX_PIXELS  # type: ignore
except Exception:
    try:
        from open_r1.two_stage.constants import COMBINED_SYSTEM_PROMPT  # type: ignore
        from open_r1.two_stage.constants import FAST_MAX_FRAMES, FAST_VIDEO_MAX_PIXELS  # type: ignore
        from open_r1.two_stage.constants import SLOW_MAX_FRAMES, SLOW_VIDEO_MAX_PIXELS  # type: ignore
    except Exception:
        COMBINED_SYSTEM_PROMPT = (
            "You are an expert at audio-visual reasoning and temporal understanding. "
            "Use <think> with either <interval> or <answer>."
        )
        FAST_MAX_FRAMES, FAST_VIDEO_MAX_PIXELS = 768, 25088
        SLOW_MAX_FRAMES, SLOW_VIDEO_MAX_PIXELS = 60, 100352

try:
    from two_stage.constants import SLOW_FPS as _SLOW_FPS_CONST  # type: ignore
except Exception:
    try:
        from open_r1.two_stage.constants import SLOW_FPS as _SLOW_FPS_CONST  # type: ignore
    except Exception:
        _SLOW_FPS_CONST = 2

try:
    from two_stage.constants import STAGE2_SHORT_THRESHOLD_SEC as _STAGE2_SHORT_SEC_CONST  # type: ignore
except Exception:
    try:
        from open_r1.two_stage.constants import STAGE2_SHORT_THRESHOLD_SEC as _STAGE2_SHORT_SEC_CONST  # type: ignore
    except Exception:
        _STAGE2_SHORT_SEC_CONST = 60.0

try:
    from two_stage.constants import STAGE2_AUDIO_MAX_SEC as _STAGE2_AUDIO_MAX_SEC_CONST  # type: ignore
except Exception:
    try:
        from open_r1.two_stage.constants import STAGE2_AUDIO_MAX_SEC as _STAGE2_AUDIO_MAX_SEC_CONST  # type: ignore
    except Exception:
        _STAGE2_AUDIO_MAX_SEC_CONST = 60.0

FAST_BASE_FPS = 1.0
SLOW_BASE_FPS = float(_SLOW_FPS_CONST)
STAGE1_MAX_KEYINT_SECONDS = 30.0
STAGE1_VIDEO_TRACK_TIMESCALE = 1000
AUDIO_MUTE_AFTER_S = 300.0
TEACHER_AUDIO_POLICY_TRIM = "trim_audio_after_300s"
TEACHER_AUDIO_POLICY_KEEP = "keep_original_audio"
TEACHER_AUDIO_POLICIES = [TEACHER_AUDIO_POLICY_TRIM, TEACHER_AUDIO_POLICY_KEEP]
STAGE1_INTERVAL_MIN_DEFAULT = 10.0
STAGE1_INTERVAL_MAX_DEFAULT = 300.0
STAGE2_SHORT_THRESHOLD_SEC = float(_STAGE2_SHORT_SEC_CONST)
STAGE2_AUDIO_MAX_SEC = float(_STAGE2_AUDIO_MAX_SEC_CONST)
IMAGE_FACTOR = 28
MAX_RATIO = 200


def _resized_side_from_pixels(max_pixels: int) -> int:
    side = int(((float(max_pixels) / (28.0 * 28.0)) ** 0.5) * 28.0)
    return max(28, side)


FAST_RESIZED = _resized_side_from_pixels(int(FAST_VIDEO_MAX_PIXELS))
SLOW_RESIZED = _resized_side_from_pixels(int(SLOW_VIDEO_MAX_PIXELS))


def _round_by_factor(number: int, factor: int) -> int:
    return round(number / factor) * factor


def _ceil_by_factor(number: float, factor: int) -> int:
    return math.ceil(number / factor) * factor


def _floor_by_factor(number: float, factor: int) -> int:
    return math.floor(number / factor) * factor


def _smart_resize_like_qwen(
    *,
    height: int,
    width: int,
    factor: int = IMAGE_FACTOR,
    min_pixels: int,
    max_pixels: int,
) -> Tuple[int, int]:
    if min(height, width) <= 0:
        raise ValueError("invalid video size")
    if max(height, width) / min(height, width) > MAX_RATIO:
        raise ValueError("video aspect ratio too large")

    h_bar = max(factor, _round_by_factor(height, factor))
    w_bar = max(factor, _round_by_factor(width, factor))

    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, _floor_by_factor(height / beta, factor))
        w_bar = max(factor, _floor_by_factor(width / beta, factor))
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = _ceil_by_factor(height * beta, factor)
        w_bar = _ceil_by_factor(width * beta, factor)
    return int(h_bar), int(w_bar)

TEACHER_SYSTEM_PROMPT_LONGVT_STAGE1 = (
    "You are a hindsight teacher for long-video multiple-choice reasoning.\n"
    "PHASE-1: global skim and zoom planning.\n"
    "Output exactly one JSON object with keys: think_stage1, decision, interval, answer.\n"
    "Hard constraints:\n"
    "- think_stage1: 4-6 sentences with at least one explicit time anchor.\n"
    "- decision must be 'interval' or 'answer'.\n"
    "- If decision='interval', interval must be [start, end] in seconds and end > start.\n"
    "- If decision='interval', choose a window that resolves uncertainty; avoid fixed-width or template-like windows.\n"
    "- Ground reasoning in both visual and audio evidence when available, with concrete time anchors.\n"
    "- If decision='answer', answer must be exactly one valid option label.\n"
    "- Do not output markdown/code fences or any extra text.\n"
    "- Keep reasoning evidence-driven; do not mention supervision, reference answer, or ground truth.\n"
)

TEACHER_SYSTEM_PROMPT_LONGVT_STAGE2 = (
    "You are a hindsight teacher for long-video multiple-choice reasoning.\n"
    "PHASE-2: zoom verification and final decision.\n"
    "You will continue from prior turns and then answer from the zoom clip.\n"
    "Output exactly one JSON object with keys: think_stage2, answer.\n"
    "Hard constraints:\n"
    "- think_stage2: 4-6 sentences with evidence, integration/revision, and final rationale.\n"
    "- You may revise or overturn the Stage1 hypothesis if zoom evidence contradicts it.\n"
    "- Reconcile visual and audio evidence on the same timeline before finalizing the answer.\n"
    "- answer must be exactly one valid option label.\n"
    "- Do not output markdown/code fences or any extra text.\n"
    "- Do not mention supervision, reference answer, or ground truth.\n"
)


# -----------------------------------------------------------------------------
# Utils
# -----------------------------------------------------------------------------


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except Exception as e:
                raise ValueError(f"JSON decode failed at {path}:{line_no}: {e}") from e
            if isinstance(obj, dict):
                yield obj


def stable_hash(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]


def letters(n: int) -> List[str]:
    alpha = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    if n <= 0:
        return []
    out: List[str] = []
    for i in range(n):
        if i < 26:
            out.append(alpha[i])
        else:
            q, r = divmod(i, 26)
            out.append(alpha[q - 1] + alpha[r])
    return out


def first_gt_interval(clue_intervals: Any, duration: float) -> List[float]:
    if isinstance(clue_intervals, list):
        for it in clue_intervals:
            if isinstance(it, (list, tuple)) and len(it) >= 2:
                try:
                    s = float(it[0])
                    e = float(it[1])
                except Exception:
                    continue
                if e > s:
                    return [max(0.0, s), max(0.0, e)]
    d = max(0.0, float(duration))
    if d <= 0.0:
        return [0.0, 1.0]
    return [0.0, min(5.0, d)]


def clamp_interval(interval: List[float], duration: float) -> List[float]:
    d = max(0.0, float(duration))
    s = max(0.0, float(interval[0]))
    e = max(0.0, float(interval[1]))
    if d > 0.0:
        s = min(s, d)
        e = min(e, d)
    if e <= s:
        e = min(d if d > 0.0 else s + 0.1, s + 0.1)
    if e <= s:
        e = s + 0.1
    # open_r1 stage1 interval max length constraint: <= min(duration/2, 360)
    max_len = min((d / 2.0) if d > 0.0 else 360.0, 360.0)
    if max_len <= 0.0:
        max_len = 1.0
    if e - s > max_len:
        e = s + max_len
    if e - s < 1.0:
        e = s + 1.0
        if d > 0.0 and e > d:
            s = max(0.0, d - 1.0)
            e = d
    if e <= s:
        e = s + 0.1
    return [round(s, 1), round(e, 1)]


def clamp_stage1_teacher_interval(
    interval: List[float],
    duration: float,
    *,
    min_len_s: float,
    max_len_s: float,
) -> List[float]:
    d = max(0.0, float(duration))
    s = max(0.0, float(interval[0]))
    e = max(0.0, float(interval[1]))

    if d > 0.0:
        s = min(s, d)
        e = min(e, d)
    if e <= s:
        e = s + 0.1

    req_min = max(0.1, float(min_len_s))
    req_max = max(req_min, float(max_len_s))

    if d > 0.0:
        eff_max = min(req_max, d)
        eff_min = min(req_min, eff_max)
    else:
        eff_min = req_min
        eff_max = req_max

    cur_len = e - s
    if cur_len < eff_min:
        e = s + eff_min
    if e - s > eff_max:
        e = s + eff_max

    if d > 0.0 and e > d:
        shift = e - d
        s = max(0.0, s - shift)
        e = d
    if e <= s:
        if d > 0.0:
            s = max(0.0, d - eff_min)
            e = d
        else:
            e = s + eff_min
    if e <= s:
        e = s + 0.1
    return [round(s, 1), round(e, 1)]


def effective_stage1_fps(duration: float) -> float:
    d = max(0.0, float(duration))
    if d <= 0.0:
        return FAST_BASE_FPS
    if d <= float(FAST_MAX_FRAMES):
        return FAST_BASE_FPS
    return max(0.05, float(FAST_MAX_FRAMES) / d)


def effective_stage2_fps(clip_len: float) -> float:
    l = max(0.0, float(clip_len))
    if l <= 0.0:
        return SLOW_BASE_FPS
    if l * SLOW_BASE_FPS <= float(SLOW_MAX_FRAMES):
        return SLOW_BASE_FPS
    return max(0.1, float(SLOW_MAX_FRAMES) / l)


def stage1_keyint_frames(fps: float) -> int:
    # Keep stage1 keyframe interval bounded by time (seconds) instead of raw frame count.
    # This avoids multi-minute/long-GOP files at very low FPS (e.g., ~0.24 fps).
    return max(1, int(round(max(0.01, float(fps)) * STAGE1_MAX_KEYINT_SECONDS)))


def parse_json_object(text: str) -> Dict[str, Any]:
    s = (text or "").strip()
    if not s:
        raise ValueError("empty model output")

    # Fast path.
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    # Try extracting the first JSON object region.
    m = re.search(r"\{.*\}", s, flags=re.DOTALL)
    if not m:
        raise ValueError("no json object found")
    candidate = m.group(0)
    obj = json.loads(candidate)
    if not isinstance(obj, dict):
        raise ValueError("json output is not object")
    return obj


def format_interval_completion(think: str, interval: List[float]) -> str:
    return f"<think>{think}</think><interval>[{interval[0]:.1f}, {interval[1]:.1f}]</interval>"


def format_answer_completion(think: str, answer: str) -> str:
    return f"<think>{think}</think><answer>{answer}</answer>"


def extract_jsonl_ids(path: Path) -> Set[str]:
    out: Set[str] = set()
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except Exception:
                continue
            if isinstance(obj, dict) and isinstance(obj.get("id"), str):
                out.add(obj["id"])
    return out


# -----------------------------------------------------------------------------
# Checkpoint + writers
# -----------------------------------------------------------------------------


class RunCheckpoint:
    def __init__(self, path: str):
        self.path = str(path)
        self.completed: Set[str] = set()
        self.failed: Dict[str, Dict[str, str]] = {}
        self.stats: Dict[str, int] = {
            "processed": 0,
            "succeeded": 0,
            "failed": 0,
            "skipped_completed": 0,
        }
        self._lock = threading.Lock()

    def load(self) -> None:
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                obj = json.load(f)
            if isinstance(obj, dict):
                self.completed = set(obj.get("completed", []))
                self.failed = dict(obj.get("failed", {}))
                self.stats.update(obj.get("stats", {}))
        except Exception as e:
            print(f"[WARN] Failed to load checkpoint: {e}")

    def save(self) -> None:
        with self._lock:
            tmp = self.path + ".tmp"
            payload = {
                "completed": sorted(self.completed),
                "failed": self.failed,
                "stats": self.stats,
            }
            ensure_parent(Path(self.path))
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
                f.write("\n")
            os.replace(tmp, self.path)

    def mark_completed(self, sample_id: str) -> None:
        with self._lock:
            self.completed.add(sample_id)
            self.failed.pop(sample_id, None)
            self.stats["processed"] = int(self.stats.get("processed", 0)) + 1
            self.stats["succeeded"] = int(self.stats.get("succeeded", 0)) + 1

    def mark_failed(self, sample_id: str, code: str, message: str) -> None:
        with self._lock:
            self.failed[sample_id] = {"code": code, "message": message[:1600]}
            self.stats["processed"] = int(self.stats.get("processed", 0)) + 1
            self.stats["failed"] = int(self.stats.get("failed", 0)) + 1

    def mark_skipped(self) -> None:
        with self._lock:
            self.stats["skipped_completed"] = (
                int(self.stats.get("skipped_completed", 0)) + 1
            )


class StreamingWriters:
    def __init__(self, *, data_jsonl_path: str, metadata_json_path: Optional[str]):
        self.data_jsonl_path = str(data_jsonl_path)
        self.metadata_json_path = (
            str(metadata_json_path) if metadata_json_path else None
        )
        ensure_parent(Path(self.data_jsonl_path))
        self._data_f = open(self.data_jsonl_path, "a", encoding="utf-8")
        self._meta_f = None
        if self.metadata_json_path:
            ensure_parent(Path(self.metadata_json_path))
            self._meta_f = open(self.metadata_json_path, "a", encoding="utf-8")
        self._lock = threading.Lock()

    def write(
        self, sample: Dict[str, Any], metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        line = json.dumps(sample, ensure_ascii=False)
        meta_line = (
            json.dumps(metadata, ensure_ascii=False) if metadata is not None else None
        )
        with self._lock:
            self._data_f.write(line)
            self._data_f.write("\n")
            self._data_f.flush()
            if self._meta_f is not None and meta_line is not None:
                self._meta_f.write(meta_line)
                self._meta_f.write("\n")
                self._meta_f.flush()

    def close(self) -> None:
        with self._lock:
            try:
                self._data_f.close()
            except Exception:
                pass
            if self._meta_f is not None:
                try:
                    self._meta_f.close()
                except Exception:
                    pass


class StreamingJsonlWriter:
    def __init__(self, path: str):
        self.path = str(path)
        ensure_parent(Path(self.path))
        self._f = open(self.path, "a", encoding="utf-8")
        self._lock = threading.Lock()

    def write(self, payload: Dict[str, Any]) -> None:
        line = json.dumps(payload, ensure_ascii=False)
        with self._lock:
            self._f.write(line)
            self._f.write("\n")
            self._f.flush()

    def close(self) -> None:
        with self._lock:
            try:
                self._f.close()
            except Exception:
                pass


# -----------------------------------------------------------------------------
# Media sandbox preprocessor (ffmpeg)
# -----------------------------------------------------------------------------


class MediaSandbox:
    def __init__(
        self,
        *,
        cache_dir: str,
        ffmpeg_bin: str = "ffmpeg",
        ffprobe_bin: str = "ffprobe",
        ffmpeg_preset: str = "ultrafast",
        ffmpeg_threads: int = 0,
    ):
        self.cache_dir = Path(cache_dir)
        self.ffmpeg_bin = ffmpeg_bin
        self.ffprobe_bin = ffprobe_bin
        self.ffmpeg_preset = str(ffmpeg_preset)
        self.ffmpeg_threads = int(ffmpeg_threads)
        self._global_lock = threading.Lock()
        self._video_locks: Dict[str, threading.Lock] = {}

        if shutil.which(self.ffmpeg_bin) is None:
            raise FileNotFoundError(f"ffmpeg not found: {self.ffmpeg_bin}")
        if shutil.which(self.ffprobe_bin) is None:
            raise FileNotFoundError(f"ffprobe not found: {self.ffprobe_bin}")

        (self.cache_dir / "muted_full").mkdir(parents=True, exist_ok=True)
        (self.cache_dir / "stage1_lowq").mkdir(parents=True, exist_ok=True)
        (self.cache_dir / "stage2_clip").mkdir(parents=True, exist_ok=True)

    def _lock_for(self, key: str) -> threading.Lock:
        with self._global_lock:
            if key not in self._video_locks:
                self._video_locks[key] = threading.Lock()
            return self._video_locks[key]

    def _run(self, cmd: List[str]) -> None:
        res = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        if res.returncode != 0:
            tail = (res.stderr or "")[-1200:]
            raise RuntimeError(f"ffmpeg/ffprobe failed: {tail}")

    def _ffmpeg_base_cmd(self) -> List[str]:
        cmd = [self.ffmpeg_bin, "-y"]
        if self.ffmpeg_threads > 0:
            cmd.extend(["-threads", str(self.ffmpeg_threads)])
        return cmd

    def probe_duration(self, video_path: str) -> float:
        cmd = [
            self.ffprobe_bin,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            video_path,
        ]
        res = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        if res.returncode != 0:
            raise RuntimeError(f"ffprobe duration failed: {(res.stderr or '')[-300:]}")
        try:
            return float((res.stdout or "").strip())
        except Exception as e:
            raise RuntimeError(
                f"invalid ffprobe duration output: {res.stdout!r}"
            ) from e

    def probe_audio_stream_index(self, video_path: str) -> Optional[int]:
        cmd = [
            self.ffprobe_bin,
            "-v",
            "error",
            "-show_streams",
            "-of",
            "json",
            video_path,
        ]
        res = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        if res.returncode != 0:
            return None
        try:
            payload = json.loads(res.stdout or "{}")
        except Exception:
            return None
        streams = payload.get("streams")
        if not isinstance(streams, list):
            return None

        audio_streams: List[Dict[str, Any]] = []
        for st in streams:
            if (
                isinstance(st, dict)
                and str(st.get("codec_type", "")).lower() == "audio"
            ):
                audio_streams.append(st)
        if not audio_streams:
            return None

        # Prefer default audio stream to avoid selecting commentary/background tracks.
        for st in audio_streams:
            disp = st.get("disposition")
            if isinstance(disp, dict) and int(disp.get("default", 0)) == 1:
                try:
                    return int(st.get("index"))
                except Exception:
                    continue
        try:
            return int(audio_streams[0].get("index"))
        except Exception:
            return None

    def probe_video_size(self, video_path: str) -> Optional[Tuple[int, int]]:
        cmd = [
            self.ffprobe_bin,
            "-v",
            "error",
            "-show_streams",
            "-of",
            "json",
            video_path,
        ]
        res = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        if res.returncode != 0:
            return None
        try:
            payload = json.loads(res.stdout or "{}")
        except Exception:
            return None
        streams = payload.get("streams")
        if not isinstance(streams, list):
            return None
        for st in streams:
            if (
                isinstance(st, dict)
                and str(st.get("codec_type", "")).lower() == "video"
            ):
                try:
                    w = int(st.get("width"))
                    h = int(st.get("height"))
                except Exception:
                    continue
                if w > 0 and h > 0:
                    return w, h
        return None

    def _aspect_scale_filter(self, *, video_path: str, side: int) -> str:
        return f"scale={side}:{side}"

    def _qwen_scale_filter(
        self,
        *,
        video_path: str,
        min_pixels: int,
        max_pixels: int,
        fallback_side: int,
    ) -> str:
        size = self.probe_video_size(video_path)
        if size is None:
            return self._aspect_scale_filter(video_path=video_path, side=fallback_side)
        width, height = size
        try:
            resized_h, resized_w = _smart_resize_like_qwen(
                height=int(height),
                width=int(width),
                factor=IMAGE_FACTOR,
                min_pixels=int(min_pixels),
                max_pixels=int(max_pixels),
            )
            return f"scale={resized_w}:{resized_h}"
        except Exception:
            return self._aspect_scale_filter(video_path=video_path, side=fallback_side)

    def probe_stream_flags(self, video_path: str) -> Tuple[bool, bool]:
        cmd = [
            self.ffprobe_bin,
            "-v",
            "error",
            "-show_streams",
            "-of",
            "json",
            video_path,
        ]
        res = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        if res.returncode != 0:
            return False, False
        try:
            payload = json.loads(res.stdout or "{}")
        except Exception:
            return False, False
        streams = payload.get("streams")
        if not isinstance(streams, list):
            return False, False
        has_video = any(
            isinstance(st, dict) and str(st.get("codec_type", "")).lower() == "video"
            for st in streams
        )
        has_audio = any(
            isinstance(st, dict) and str(st.get("codec_type", "")).lower() == "audio"
            for st in streams
        )
        return has_video, has_audio

    def run_basic_qc(
        self,
        *,
        video_path: str,
        stage_name: str,
        require_audio: bool,
        min_duration_s: float = 0.1,
        min_file_size_bytes: int = 1024,
    ) -> Tuple[bool, Dict[str, Any]]:
        details: Dict[str, Any] = {
            "stage_name": stage_name,
            "path": video_path,
            "require_audio": bool(require_audio),
            "min_duration_s": float(min_duration_s),
            "min_file_size_bytes": int(min_file_size_bytes),
            "decision": "pass",
        }
        if not os.path.exists(video_path):
            details.update({"decision": "fail", "reason": "missing_file"})
            return False, details

        file_size = int(os.path.getsize(video_path))
        details["file_size_bytes"] = file_size
        if file_size < int(min_file_size_bytes):
            details.update({"decision": "fail", "reason": "file_too_small"})
            return False, details

        try:
            duration = float(self.probe_duration(video_path))
        except Exception as e:
            details.update(
                {
                    "decision": "fail",
                    "reason": "ffprobe_duration_failed",
                    "error": str(e)[:300],
                }
            )
            return False, details
        details["duration_s"] = duration
        if duration <= float(min_duration_s):
            details.update({"decision": "fail", "reason": "invalid_duration"})
            return False, details

        has_video, has_audio = self.probe_stream_flags(video_path)
        details["has_video"] = bool(has_video)
        details["has_audio"] = bool(has_audio)
        if not has_video:
            details.update({"decision": "fail", "reason": "missing_video_stream"})
            return False, details
        if require_audio and not has_audio:
            details.update({"decision": "fail", "reason": "missing_audio_stream"})
            return False, details
        return True, details

    def probe_frame_luma_yavg(
        self, *, video_path: str, timestamp_s: float
    ) -> Optional[float]:
        ts = max(0.0, float(timestamp_s))
        cmd = [
            self.ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "info",
            "-ss",
            f"{ts:.3f}",
            "-i",
            video_path,
            "-vf",
            "signalstats,metadata=print:file=-",
            "-frames:v",
            "1",
            "-f",
            "null",
            "-",
        ]
        res = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        if res.returncode != 0:
            return None
        out = res.stdout or ""
        vals = re.findall(r"lavfi\.signalstats\.YAVG=([0-9.]+)", out)
        if not vals:
            return None
        try:
            return float(vals[-1])
        except Exception:
            return None

    def run_black_frame_qc(
        self,
        *,
        video_path: str,
        stage_name: str,
        sample_points: int,
        black_yavg_threshold: float,
        black_fail_ratio: float,
    ) -> Tuple[bool, Dict[str, Any]]:
        details: Dict[str, Any] = {
            "stage_name": stage_name,
            "path": video_path,
            "sample_points": int(sample_points),
            "black_yavg_threshold": float(black_yavg_threshold),
            "black_fail_ratio": float(black_fail_ratio),
            "decision": "pass",
        }
        try:
            duration = float(self.probe_duration(video_path))
        except Exception as e:
            details.update(
                {
                    "decision": "fail",
                    "reason": "ffprobe_duration_failed",
                    "error": str(e)[:300],
                }
            )
            return False, details
        details["duration_s"] = duration

        n = max(1, int(sample_points))
        if duration <= 0.0:
            timestamps = [0.0]
        else:
            step = duration / float(n + 1)
            timestamps = [step * float(i) for i in range(1, n + 1)]
        samples: List[Dict[str, Any]] = []
        for ts in timestamps:
            yavg = self.probe_frame_luma_yavg(video_path=video_path, timestamp_s=ts)
            samples.append(
                {
                    "timestamp_s": round(ts, 3),
                    "yavg": None if yavg is None else round(yavg, 3),
                }
            )

        decoded = [s for s in samples if s["yavg"] is not None]
        if not decoded:
            details.update(
                {
                    "decision": "fail",
                    "reason": "frame_decode_failed",
                    "samples": samples,
                }
            )
            return False, details

        threshold = float(black_yavg_threshold)
        black_cnt = sum(1 for s in decoded if float(s["yavg"]) <= threshold)
        black_ratio = float(black_cnt) / float(len(decoded))
        details["samples"] = samples
        details["decoded_count"] = len(decoded)
        details["black_count"] = black_cnt
        details["black_ratio"] = round(black_ratio, 4)

        if black_ratio >= float(black_fail_ratio):
            details.update({"decision": "fail", "reason": "black_frame_ratio_too_high"})
            return False, details
        return True, details

    def probe_has_audio(self, video_path: str) -> bool:
        return self.probe_audio_stream_index(video_path) is not None

    def _map_video_audio_args(self, *, audio_stream_index: Optional[int]) -> List[str]:
        args = ["-map", "0:v:0"]
        if audio_stream_index is not None:
            args.extend(["-map", f"0:{int(audio_stream_index)}?"])
        else:
            args.append("-an")
        return args

    def _resolve_media_input(
        self, *, src_path: str, muted_full_path: Optional[str]
    ) -> str:
        if muted_full_path and os.path.exists(muted_full_path):
            return muted_full_path
        return src_path

    def _audio_filter_for_stage2(
        self,
        *,
        clip_len: float,
        stage2_short_threshold_sec: float,
        stage2_audio_max_sec: float,
    ) -> Tuple[bool, Optional[str]]:
        short_threshold = max(0.0, float(stage2_short_threshold_sec))
        audio_cap = max(0.0, float(stage2_audio_max_sec))
        if clip_len <= short_threshold:
            return True, None
        if audio_cap <= 0.0:
            return False, None
        keep_len = min(max(0.0, float(clip_len)), audio_cap)
        if keep_len <= 0.0:
            return False, None
        return True, f"atrim=end={keep_len:.3f},asetpts=PTS-STARTPTS"

    def build_muted_full(self, *, video_uid: str, src_path: str) -> str:
        out = self.cache_dir / "muted_full" / f"{video_uid}.mp4"
        if out.exists() and out.stat().st_size > 0:
            return str(out)

        lock = self._lock_for(f"muted::{video_uid}")
        with lock:
            if out.exists() and out.stat().st_size > 0:
                return str(out)
            tmp = out.with_suffix(".tmp.mp4")
            audio_stream_index = self.probe_audio_stream_index(src_path)
            has_audio = audio_stream_index is not None
            cmd = self._ffmpeg_base_cmd()
            cmd.extend(["-i", src_path])
            cmd.extend(
                self._map_video_audio_args(audio_stream_index=audio_stream_index)
            )
            if has_audio:
                # Keep only the first N seconds of audio track; no silent tail after N.
                cmd.extend(
                    ["-af", f"atrim=end={AUDIO_MUTE_AFTER_S},asetpts=PTS-STARTPTS"]
                )
            cmd.extend(
                [
                    "-c:v",
                    "libx264",
                    "-preset",
                    self.ffmpeg_preset,
                    "-crf",
                    "22",
                ]
            )
            if has_audio:
                cmd.extend(["-c:a", "aac"])
            cmd.extend(["-movflags", "+faststart", str(tmp)])
            self._run(cmd)
            os.replace(tmp, out)
            return str(out)

    def build_stage1_lowq(
        self,
        *,
        video_uid: str,
        src_path: str,
        fps: float,
        audio_policy: str,
        muted_full_path: Optional[str] = None,
    ) -> str:
        input_path = self._resolve_media_input(
            src_path=src_path, muted_full_path=muted_full_path
        )
        tag = stable_hash(
            f"{video_uid}|{fps:.5f}|{audio_policy}|{Path(input_path).name}"
        )
        out = self.cache_dir / "stage1_lowq" / f"{video_uid}_{tag}.mp4"
        if out.exists() and out.stat().st_size > 0:
            return str(out)

        lock = self._lock_for(f"s1::{video_uid}::{tag}")
        with lock:
            if out.exists() and out.stat().st_size > 0:
                return str(out)
            tmp = out.with_suffix(".tmp.mp4")
            scale_filter = self._qwen_scale_filter(
                video_path=input_path,
                min_pixels=int(FAST_VIDEO_MAX_PIXELS),
                max_pixels=int(FAST_VIDEO_MAX_PIXELS),
                fallback_side=FAST_RESIZED,
            )
            vf = f"fps={fps:.6f},{scale_filter}"
            gop = stage1_keyint_frames(fps)
            audio_stream_index = self.probe_audio_stream_index(input_path)
            has_audio = audio_stream_index is not None

            cmd = self._ffmpeg_base_cmd()
            cmd.extend(["-i", input_path, "-vf", vf])
            cmd.extend(
                self._map_video_audio_args(audio_stream_index=audio_stream_index)
            )
            if has_audio:
                # Stage1 lowq keeps legacy behavior: only retain first 300s audio.
                cmd.extend(
                    ["-af", f"atrim=end={AUDIO_MUTE_AFTER_S},asetpts=PTS-STARTPTS"]
                )
            cmd.extend(
                [
                    "-c:v",
                    "libx264",
                    "-preset",
                    self.ffmpeg_preset,
                    "-crf",
                    "30",
                    "-g",
                    str(gop),
                    "-keyint_min",
                    "1",
                    "-sc_threshold",
                    "0",
                    "-video_track_timescale",
                    str(STAGE1_VIDEO_TRACK_TIMESCALE),
                ]
            )
            if has_audio:
                cmd.extend(["-c:a", "aac", "-b:a", "64k"])
            cmd.extend(["-movflags", "+faststart", str(tmp)])
            self._run(cmd)
            os.replace(tmp, out)
            return str(out)

    def build_stage2_clip(
        self,
        *,
        video_uid: str,
        src_path: str,
        start: float,
        end: float,
        fps: float,
        audio_policy: str,
        stage2_short_threshold_sec: float = STAGE2_SHORT_THRESHOLD_SEC,
        stage2_audio_max_sec: float = STAGE2_AUDIO_MAX_SEC,
        muted_full_path: Optional[str] = None,
    ) -> str:
        input_path = self._resolve_media_input(
            src_path=src_path, muted_full_path=muted_full_path
        )
        tag = stable_hash(
            f"{video_uid}|{start:.3f}|{end:.3f}|{fps:.5f}|{audio_policy}"
            f"|{stage2_short_threshold_sec:.3f}|{stage2_audio_max_sec:.3f}|{Path(input_path).name}"
        )
        out = self.cache_dir / "stage2_clip" / f"{video_uid}_{tag}.mp4"
        if out.exists() and out.stat().st_size > 0:
            return str(out)

        lock = self._lock_for(f"s2::{video_uid}::{tag}")
        with lock:
            if out.exists() and out.stat().st_size > 0:
                return str(out)
            tmp = out.with_suffix(".tmp.mp4")
            scale_filter = self._qwen_scale_filter(
                video_path=input_path,
                min_pixels=int(SLOW_VIDEO_MAX_PIXELS),
                max_pixels=int(SLOW_VIDEO_MAX_PIXELS),
                fallback_side=SLOW_RESIZED,
            )
            vf = f"fps={fps:.6f},{scale_filter}"
            clip_len = max(0.1, end - start)
            audio_stream_index = self.probe_audio_stream_index(input_path)
            keep_audio, audio_filter = self._audio_filter_for_stage2(
                clip_len=clip_len,
                stage2_short_threshold_sec=stage2_short_threshold_sec,
                stage2_audio_max_sec=stage2_audio_max_sec,
            )

            cmd = self._ffmpeg_base_cmd()
            cmd.extend(
                [
                    "-ss",
                    f"{start:.3f}",
                    "-t",
                    f"{clip_len:.3f}",
                    "-i",
                    input_path,
                    "-vf",
                    vf,
                ]
            )
            if keep_audio and audio_stream_index is not None:
                cmd.extend(
                    self._map_video_audio_args(audio_stream_index=audio_stream_index)
                )
                if audio_filter:
                    cmd.extend(["-af", audio_filter])
            else:
                cmd.extend(["-map", "0:v:0", "-an"])
            cmd.extend(
                [
                    "-c:v",
                    "libx264",
                    "-preset",
                    self.ffmpeg_preset,
                    "-crf",
                    "25",
                ]
            )
            if keep_audio and audio_stream_index is not None:
                cmd.extend(["-c:a", "aac", "-b:a", "96k"])
            cmd.extend(["-movflags", "+faststart", str(tmp)])
            self._run(cmd)
            os.replace(tmp, out)
            return str(out)


# -----------------------------------------------------------------------------
# Gemini client
# -----------------------------------------------------------------------------


class GeminiInlineClient:
    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str,
        max_retries: int,
        retry_delay_s: float,
        max_output_tokens: int,
        temperature: float,
    ):
        from google import genai
        from google.genai import types

        self._types = types
        self._client = genai.Client(
            api_key=str(api_key),
            http_options=types.HttpOptions(api_version="v1", base_url=str(base_url)),
        )
        self.model = str(model)
        self.max_retries = int(max_retries)
        self.retry_delay_s = float(retry_delay_s)
        self.max_output_tokens = int(max_output_tokens)
        self.temperature = float(temperature)

    def _response_debug_suffix(self, response: Any, text: str) -> str:
        parts: List[str] = [
            f"model={self.model}",
            f"max_output_tokens={self.max_output_tokens}",
        ]
        try:
            candidates = getattr(response, "candidates", None) or []
            if candidates:
                finish_reason = getattr(candidates[0], "finish_reason", None)
                if finish_reason is not None:
                    parts.append(f"finish_reason={finish_reason}")
        except Exception:
            pass
        try:
            usage = getattr(response, "usage_metadata", None)
            if usage is not None:
                for key in (
                    "prompt_token_count",
                    "candidates_token_count",
                    "thoughts_token_count",
                    "total_token_count",
                ):
                    val = getattr(usage, key, None)
                    if val is not None:
                        parts.append(f"{key}={val}")
        except Exception:
            pass

        preview = (text or "")[:200].replace("\n", "\\n")
        parts.append(f"text_len={len(text or '')}")
        parts.append(f"has_closing_brace={'}' in (text or '')}")
        if preview:
            parts.append(f"text_head={preview!r}")
        return " | " + ", ".join(parts)

    def _is_rate_limit_error(self, err: str) -> bool:
        s = (err or "").lower()
        return (
            ("429" in s)
            or ("rate" in s)
            or ("quota" in s)
            or ("resource_exhausted" in s)
        )

    def _generate_json_from_contents(self, *, contents: List[Any]) -> Dict[str, Any]:
        last_err: Optional[str] = None
        for attempt in range(max(1, self.max_retries)):
            response: Optional[Any] = None
            text = ""
            try:
                response = self._client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=self._types.GenerateContentConfig(
                        max_output_tokens=self.max_output_tokens,
                        temperature=self.temperature,
                        response_mime_type="application/json",
                    ),
                )
                text = ((response.text or "").strip() if response else "").strip()
                return parse_json_object(text)
            except Exception as e:
                last_err = str(e)
                if response is not None:
                    last_err = f"{last_err}{self._response_debug_suffix(response, text)}"
                if attempt < self.max_retries - 1:
                    wait = (
                        self.retry_delay_s
                        * (2 if self._is_rate_limit_error(last_err) else 1)
                        * (attempt + 1)
                    )
                    time.sleep(wait)
                    continue
                raise RuntimeError(f"Gemini call failed: {last_err}") from e
        raise RuntimeError(f"Gemini call failed: {last_err}")

    def generate_json(
        self, *, video_path: str, system_prompt: str, user_prompt: str
    ) -> Dict[str, Any]:
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"video not found: {video_path}")

        with open(video_path, "rb") as f:
            video_bytes = f.read()

        return self._generate_json_from_contents(
            contents=[
                system_prompt,
                self._types.Part.from_bytes(data=video_bytes, mime_type="video/mp4"),
                user_prompt,
            ]
        )

    def generate_json_from_turns(
        self,
        *,
        system_prompt: str,
        turns: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        role_map = {"assistant": "model", "model": "model", "user": "user"}
        contents: List[Any] = [system_prompt]

        for turn in turns:
            role = str(turn.get("role", "user")).strip().lower()
            if role not in role_map:
                role = "user"
            raw_parts = turn.get("parts")
            if not isinstance(raw_parts, list) or len(raw_parts) == 0:
                continue

            parts: List[Any] = []
            for p in raw_parts:
                if not isinstance(p, dict):
                    continue
                p_type = str(p.get("type", "")).strip().lower()
                if p_type == "text":
                    parts.append(self._types.Part(text=str(p.get("text", ""))))
                elif p_type == "video":
                    vpath = str(p.get("video", "")).strip()
                    if not vpath or not os.path.exists(vpath):
                        raise FileNotFoundError(f"video not found: {vpath}")
                    with open(vpath, "rb") as f:
                        vbytes = f.read()
                    parts.append(
                        self._types.Part.from_bytes(data=vbytes, mime_type="video/mp4")
                    )

            if parts:
                contents.append(self._types.Content(role=role_map[role], parts=parts))

        return self._generate_json_from_contents(contents=contents)


class ThreadLocalClientFactory:
    def __init__(self, **kwargs: Any):
        self.kwargs = kwargs
        self._local = threading.local()

    def get(self) -> GeminiInlineClient:
        c = getattr(self._local, "client", None)
        if c is None:
            c = GeminiInlineClient(**self.kwargs)
            self._local.client = c
        return c


# -----------------------------------------------------------------------------
# Prompt builders
# -----------------------------------------------------------------------------


def build_mcq_text(question: str, choices: List[str]) -> str:
    labels = letters(len(choices))
    lines = [question.strip(), "", "Options:"]
    for i, c in enumerate(choices):
        lab = labels[i] if i < len(labels) else f"OPT{i + 1}"
        lines.append(f"{lab}. {c}")
    return "\n".join(lines)


def build_stage1_prompt(
    *,
    question_text: str,
    valid_labels: List[str],
    gt_label: str,
    gt_interval: List[float],
    duration: float,
    min_interval_s: float,
    max_interval_s: float,
    stage2_short_threshold_sec: float,
    stage2_audio_max_sec: float,
) -> str:
    labels_text = ", ".join(valid_labels)
    return (
        "HINDSIGHT TEACHER MODE (Stage-1 global skim).\n"
        "You are given a low-quality full-video overview input. Simulate first-pass reasoning before zoom.\n"
        "You are also given reference answer/interval for supervision, but still write natural reasoning.\n\n"
        f"{question_text}\n\n"
        f"Reference answer (for supervision): {gt_label}\n"
        f"Reference interval (for supervision): [{gt_interval[0]:.1f}, {gt_interval[1]:.1f}]\n"
        f"Video duration: {duration:.1f} seconds\n"
        "Decision policy:\n"
        "- decision='interval' if zoom is needed\n"
        "- decision='answer' if already confident\n"
        "- interval must be [start, end] in seconds\n"
        f"- if decision='interval', target interval length should be {min_interval_s:.0f} to {max_interval_s:.0f} seconds\n"
        "Stage1 media contract:\n"
        "- the full-video overview keeps visual frames across the video\n"
        "- audio is available only for the first 300 seconds when audio_policy=trim_audio_after_300s\n"
        "- for events after 300s, do not claim audio evidence from the global overview unless later audio is provided by zoom\n"
        "Stage2 media contract (fixed):\n"
        f"- if interval length <= {stage2_short_threshold_sec:.0f}s: zoom audio covers [start, end]\n"
        f"- if interval length > {stage2_short_threshold_sec:.0f}s: zoom audio covers only [start, start+{stage2_audio_max_sec:.0f}s]\n"
        "- zoom video always covers [start, end]\n"
        "- choose interval so decisive audio evidence stays inside the available audio window\n"
        f"- answer must be one letter from: {labels_text}\n\n"
        "Return JSON only with keys:\n"
        '{"think_stage1":"...","decision":"interval|answer","interval":[s,e],"answer":"X"}'
    )


def build_stage2_turn_prompt(
    *,
    question_text: str,
    valid_labels: List[str],
    gt_label: str,
    zoom_interval: List[float],
    stage2_short_threshold_sec: float,
    stage2_audio_max_sec: float,
) -> str:
    labels_text = ", ".join(valid_labels)
    return (
        "HINDSIGHT TEACHER MODE (Stage-2 zoom verification with trajectory context).\n"
        "Continue from previous turns. Use the zoom clip as tool return evidence and provide final answer.\n\n"
        f"{question_text}\n\n"
        f"Zoom interval: [{zoom_interval[0]:.1f}, {zoom_interval[1]:.1f}]\n"
        "Stage2 media contract for this clip:\n"
        f"- let L = end - start\n"
        f"- if L <= {stage2_short_threshold_sec:.0f}s: audio evidence can come from [start, end]\n"
        f"- if L > {stage2_short_threshold_sec:.0f}s: audio evidence is available only in [start, start+{stage2_audio_max_sec:.0f}s]\n"
        f"- when L > {stage2_short_threshold_sec:.0f}s, do not claim late audio cues beyond start+{stage2_audio_max_sec:.0f}s\n"
        "- visual evidence still spans [start, end]\n\n"
        f"Reference answer (for supervision): {gt_label}\n"
        f"Answer must be one letter from: {labels_text}\n\n"
        "Return JSON only with keys:\n"
        '{"think_stage2":"...","answer":"X"}'
    )


def build_teacher_system_prompt(style: str, stage: int) -> str:
    s = str(style).strip().lower()
    if s == "qwen_combined":
        return COMBINED_SYSTEM_PROMPT
    if stage == 1:
        return TEACHER_SYSTEM_PROMPT_LONGVT_STAGE1
    return TEACHER_SYSTEM_PROMPT_LONGVT_STAGE2


# -----------------------------------------------------------------------------
# Build sample
# -----------------------------------------------------------------------------


def pick_gt_label(row: Dict[str, Any], labels: List[str]) -> str:
    cand = str(row.get("right_answer", "")).strip().upper()
    if cand in labels:
        return cand
    answer = str(row.get("answer", "")).strip().lower()
    choices = row.get("choices", [])
    if isinstance(choices, list):
        for i, c in enumerate(choices):
            if str(c).strip().lower() == answer and i < len(labels):
                return labels[i]
    return labels[0] if labels else "A"


def build_stage1_user_content(
    video_path: str, prompt: str, fps: float
) -> List[Dict[str, Any]]:
    return [
        {
            "type": "video",
            "video": video_path,
            "fps": float(fps),
            "max_pixels": int(FAST_VIDEO_MAX_PIXELS),
            "min_pixels": int(FAST_VIDEO_MAX_PIXELS),
            "max_frames": int(FAST_MAX_FRAMES),
        },
        {"type": "text", "text": prompt},
    ]


def build_stage2_user_content(
    video_path: str, prompt: str, interval: List[float], fps: float
) -> List[Dict[str, Any]]:
    s, e = float(interval[0]), float(interval[1])
    return [
        {"type": "text", "text": prompt},
        {
            "type": "video",
            "video": video_path,
            "video_start": float(s),
            "video_end": float(e),
            "fps": float(fps),
            "max_pixels": int(SLOW_VIDEO_MAX_PIXELS),
            "min_pixels": int(SLOW_VIDEO_MAX_PIXELS),
            "max_frames": int(SLOW_MAX_FRAMES),
        },
    ]


@dataclass
class BuildResult:
    sample_id: str
    sample: Optional[Dict[str, Any]]
    metadata: Optional[Dict[str, Any]]
    error_code: Optional[str]
    error_message: Optional[str]


def load_allowlist_ids(path: str) -> Optional[Set[str]]:
    path_text = str(path).strip()
    if not path_text:
        return None
    allowlist: Set[str] = set()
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


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build CG-Bench two-stage hindsight SFT with Gemini"
    )
    parser.add_argument(
        "--input_pool_jsonl",
        type=str,
        default="data_factory/sft-cot/output/cgbench_balanced/balanced_pool.jsonl",
    )
    parser.add_argument(
        "--output_jsonl",
        type=str,
        default="data_factory/sft-cot/output/cgbench_hindsight/cgbench_two_stage_sft.jsonl",
    )
    parser.add_argument(
        "--output_metadata_json",
        type=str,
        default=None,
        help="Append-only NDJSON metadata path (sample-only)",
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default=None,
        help="Checkpoint JSON path (separate from dataset/metadata)",
    )
    parser.add_argument("--gemini_api_key", type=str, default=None)
    parser.add_argument("--gemini_model", type=str, default="gemini-3-flash-preview")
    parser.add_argument(
        "--gemini_base_url",
        type=str,
        default=os.environ.get("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta"),
    )
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument(
        "--id_allowlist",
        type=str,
        default="",
        help="可选：仅处理此文件中的样本 id（每行可为纯 id 或含 id 字段的 JSON）",
    )
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--max_retries", type=int, default=3)
    parser.add_argument("--retry_delay_s", type=float, default=2.0)
    parser.add_argument("--gemini_max_output_tokens", type=int, default=1536)
    parser.add_argument("--gemini_temperature", type=float, default=0.2)
    parser.add_argument("--strict_teacher", action="store_true")
    parser.add_argument(
        "--teacher_prompt_style",
        type=str,
        default="longvt_hindsight",
        choices=["longvt_hindsight", "qwen_combined"],
    )
    parser.add_argument(
        "--stage2_input_template",
        type=str,
        default="trajectory",
        choices=["trajectory", "zoom_only"],
    )
    parser.add_argument(
        "--stage1_interval_min_s", type=float, default=STAGE1_INTERVAL_MIN_DEFAULT
    )
    parser.add_argument(
        "--stage1_interval_max_s", type=float, default=STAGE1_INTERVAL_MAX_DEFAULT
    )
    parser.add_argument(
        "--stage2_short_threshold_sec", type=float, default=STAGE2_SHORT_THRESHOLD_SEC
    )
    parser.add_argument(
        "--stage2_audio_max_sec", type=float, default=STAGE2_AUDIO_MAX_SEC
    )
    parser.add_argument("--min_think_stage1", type=int, default=40)
    parser.add_argument("--min_think_stage2", type=int, default=60)
    parser.add_argument("--ffmpeg_bin", type=str, default="ffmpeg")
    parser.add_argument("--ffprobe_bin", type=str, default="ffprobe")
    parser.add_argument(
        "--audio_policy",
        type=str,
        default=TEACHER_AUDIO_POLICY_TRIM,
        choices=TEACHER_AUDIO_POLICIES,
    )
    parser.add_argument(
        "--media_pipeline_mode",
        type=str,
        default="direct",
        choices=["direct", "muted_cache"],
        help="direct: build stage media directly from source for speed; muted_cache: keep legacy muted_full intermediate",
    )
    parser.add_argument(
        "--ffmpeg_preset",
        type=str,
        default="ultrafast",
        help="ffmpeg x264 preset for stage media generation",
    )
    parser.add_argument(
        "--ffmpeg_threads",
        type=int,
        default=0,
        help="ffmpeg -threads value; 0 means ffmpeg auto",
    )
    parser.add_argument(
        "--sandbox_cache_dir",
        type=str,
        default="data_factory/sft-cot/output/cgbench_hindsight/sandbox_cache",
    )
    parser.add_argument(
        "--disable_media_qc",
        action="store_true",
        help="Disable basic media QC gate (not recommended).",
    )
    parser.add_argument(
        "--qc_fail_jsonl",
        type=str,
        default=None,
        help="Append-only QC failure NDJSON path.",
    )
    parser.add_argument(
        "--disable_black_frame_qc",
        action="store_true",
        help="Disable sampled black-frame QC gate.",
    )
    parser.add_argument("--qc_black_sample_points", type=int, default=3)
    parser.add_argument("--qc_black_yavg_threshold", type=float, default=8.0)
    parser.add_argument("--qc_black_fail_ratio", type=float, default=1.0)
    return parser.parse_args()


def main() -> int:
    run_start_ts = time.time()
    args = parse_args()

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
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ckpt_path = args.checkpoint_path or (str(out_path) + ".checkpoint.json")
    ckpt = RunCheckpoint(ckpt_path)
    ckpt.load()

    # Union existing output IDs for safer resume.
    existing_ids = extract_jsonl_ids(out_path)
    if existing_ids:
        ckpt.completed |= existing_ids

    metadata_path = args.output_metadata_json
    if metadata_path is None:
        metadata_path = str(out_path.with_suffix(out_path.suffix + ".metadata.ndjson"))

    writers = StreamingWriters(
        data_jsonl_path=str(out_path), metadata_json_path=metadata_path
    )
    qc_fail_path = args.qc_fail_jsonl
    if qc_fail_path is None:
        qc_fail_path = str(out_path.with_suffix(out_path.suffix + ".qc_failed.ndjson"))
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
        sample_id = str(row.get("id", "")).strip()
        if not sample_id:
            continue
        if sample_id in ckpt.completed:
            ckpt.mark_skipped()
            continue
        pending.append(row)

    print(f"[INFO] Pending rows: {len(pending)}")

    strict_teacher = bool(args.strict_teacher)
    stage1_sys_prompt = build_teacher_system_prompt(args.teacher_prompt_style, stage=1)
    stage2_sys_prompt = build_teacher_system_prompt(args.teacher_prompt_style, stage=2)
    stage1_interval_min_s = float(args.stage1_interval_min_s)
    stage1_interval_max_s = float(args.stage1_interval_max_s)
    if stage1_interval_max_s < stage1_interval_min_s:
        stage1_interval_max_s = stage1_interval_min_s
    stage2_short_threshold_sec = max(0.0, float(args.stage2_short_threshold_sec))
    stage2_audio_max_sec = max(0.0, float(args.stage2_audio_max_sec))
    audio_policy = str(args.audio_policy).strip().lower()
    media_pipeline_mode = str(args.media_pipeline_mode).strip().lower()

    def process_one(row: Dict[str, Any]) -> BuildResult:
        sample_id = str(row.get("id", "")).strip()
        video_path = str(row.get("video_path", "")).strip()
        video_uid = str(row.get("video_uid", "")).strip() or stable_hash(video_path)

        try:
            if not video_path or not os.path.exists(video_path):
                return BuildResult(
                    sample_id,
                    None,
                    None,
                    "missing_video",
                    f"video not found: {video_path}",
                )

            duration = float(row.get("duration", 0.0) or 0.0)
            if duration <= 0.0:
                duration = media.probe_duration(video_path)

            choices = row.get("choices")
            if not isinstance(choices, list) or len(choices) == 0:
                return BuildResult(
                    sample_id, None, None, "invalid_choices", "choices missing"
                )

            label_space = letters(len(choices))
            gt_label = pick_gt_label(row, label_space)
            gt_interval = clamp_interval(
                first_gt_interval(row.get("clue_intervals"), duration), duration
            )

            q_text = build_mcq_text(
                str(row.get("question", "")), [str(c) for c in choices]
            )
            s1_prompt = build_stage1_prompt(
                question_text=q_text,
                valid_labels=label_space,
                gt_label=gt_label,
                gt_interval=gt_interval,
                duration=duration,
                min_interval_s=stage1_interval_min_s,
                max_interval_s=stage1_interval_max_s,
                stage2_short_threshold_sec=stage2_short_threshold_sec,
                stage2_audio_max_sec=stage2_audio_max_sec,
            )

            # Build teacher media inputs.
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
                    video_path=s1_video,
                    stage_name="stage1_lowq",
                    require_audio=True,
                )
                if not s1_ok:
                    qc_fail_writer.write(
                        {
                            "sample_id": sample_id,
                            "error_code": "qc_failed_stage1_lowq",
                            "error_message": str(
                                s1_qc.get("reason", "stage1_lowq_qc_failed")
                            ),
                            "source_video": video_path,
                            "generated_video": s1_video,
                            "audio_policy": audio_policy,
                            "media_pipeline_mode": media_pipeline_mode,
                            "qc": s1_qc,
                        }
                    )
                    return BuildResult(
                        sample_id,
                        None,
                        None,
                        "qc_failed_stage1_lowq",
                        str(s1_qc.get("reason", "stage1_lowq_qc_failed")),
                    )
                if black_qc_enabled:
                    s1_black_ok, s1_black_qc = media.run_black_frame_qc(
                        video_path=s1_video,
                        stage_name="stage1_lowq",
                        sample_points=int(args.qc_black_sample_points),
                        black_yavg_threshold=float(args.qc_black_yavg_threshold),
                        black_fail_ratio=float(args.qc_black_fail_ratio),
                    )
                    if not s1_black_ok:
                        qc_fail_writer.write(
                            {
                                "sample_id": sample_id,
                                "error_code": "qc_failed_stage1_blackframe",
                                "error_message": str(
                                    s1_black_qc.get(
                                        "reason", "stage1_blackframe_qc_failed"
                                    )
                                ),
                                "source_video": video_path,
                                "generated_video": s1_video,
                                "audio_policy": audio_policy,
                                "media_pipeline_mode": media_pipeline_mode,
                                "qc": s1_black_qc,
                            }
                        )
                        return BuildResult(
                            sample_id,
                            None,
                            None,
                            "qc_failed_stage1_blackframe",
                            str(
                                s1_black_qc.get("reason", "stage1_blackframe_qc_failed")
                            ),
                        )

            c = client_factory.get()
            t0 = time.time()
            s1_obj = c.generate_json(
                video_path=s1_video,
                system_prompt=stage1_sys_prompt,
                user_prompt=s1_prompt,
            )
            t1 = time.time()

            think_stage1 = str(s1_obj.get("think_stage1", "")).strip()
            decision = str(s1_obj.get("decision", "interval")).strip().lower()
            if decision not in {"interval", "answer"}:
                decision = "interval"

            raw_interval = s1_obj.get("interval")
            parsed_interval: Optional[List[float]] = None
            if isinstance(raw_interval, list) and len(raw_interval) >= 2:
                try:
                    parsed_interval = [float(raw_interval[0]), float(raw_interval[1])]
                except Exception:
                    parsed_interval = None

            zoom_interval: Optional[List[float]] = None
            if decision == "interval":
                zoom_interval = clamp_stage1_teacher_interval(
                    parsed_interval or gt_interval,
                    duration,
                    min_len_s=stage1_interval_min_s,
                    max_len_s=stage1_interval_max_s,
                )

            if len(think_stage1) < int(args.min_think_stage1):
                msg = f"stage1 think too short: {len(think_stage1)}"
                if strict_teacher:
                    return BuildResult(sample_id, None, None, "short_think_stage1", msg)
                think_stage1 = "I inspect the global video context and identify key evidence before deciding whether zoom is needed."

            stage1_mode = decision
            if stage1_mode == "answer":
                stage1_completion = format_answer_completion(think_stage1, gt_label)
                stage1_interval = None
            else:
                assert zoom_interval is not None
                stage1_completion = format_interval_completion(
                    think_stage1, zoom_interval
                )
                stage1_interval = [float(zoom_interval[0]), float(zoom_interval[1])]

            s2_fps: Optional[float] = None
            s2_video: Optional[str] = None
            stage2_completion: Optional[str] = None
            stage2_latency_s: Optional[float] = None

            if stage1_mode == "interval":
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
                        video_path=s2_video,
                        stage_name="stage2_clip",
                        require_audio=True,
                    )
                    if not s2_ok:
                        qc_fail_writer.write(
                            {
                                "sample_id": sample_id,
                                "error_code": "qc_failed_stage2_clip",
                                "error_message": str(
                                    s2_qc.get("reason", "stage2_clip_qc_failed")
                                ),
                                "source_video": video_path,
                                "generated_video": s2_video,
                                "audio_policy": audio_policy,
                                "media_pipeline_mode": media_pipeline_mode,
                                "qc": s2_qc,
                            }
                        )
                        return BuildResult(
                            sample_id,
                            None,
                            None,
                            "qc_failed_stage2_clip",
                            str(s2_qc.get("reason", "stage2_clip_qc_failed")),
                        )
                    if black_qc_enabled:
                        s2_black_ok, s2_black_qc = media.run_black_frame_qc(
                            video_path=s2_video,
                            stage_name="stage2_clip",
                            sample_points=int(args.qc_black_sample_points),
                            black_yavg_threshold=float(args.qc_black_yavg_threshold),
                            black_fail_ratio=float(args.qc_black_fail_ratio),
                        )
                        if not s2_black_ok:
                            qc_fail_writer.write(
                                {
                                    "sample_id": sample_id,
                                    "error_code": "qc_failed_stage2_blackframe",
                                    "error_message": str(
                                        s2_black_qc.get(
                                            "reason", "stage2_blackframe_qc_failed"
                                        )
                                    ),
                                    "source_video": video_path,
                                    "generated_video": s2_video,
                                    "audio_policy": audio_policy,
                                    "media_pipeline_mode": media_pipeline_mode,
                                    "qc": s2_black_qc,
                                }
                            )
                            return BuildResult(
                                sample_id,
                                None,
                                None,
                                "qc_failed_stage2_blackframe",
                                str(
                                    s2_black_qc.get("reason", "stage2_blackframe_qc_failed")
                                ),
                            )

                s2_prompt = build_stage2_turn_prompt(
                    question_text=q_text,
                    valid_labels=label_space,
                    gt_label=gt_label,
                    zoom_interval=zoom_interval,
                    stage2_short_threshold_sec=stage2_short_threshold_sec,
                    stage2_audio_max_sec=stage2_audio_max_sec,
                )

                if str(args.stage2_input_template).strip().lower() == "trajectory":
                    s2_obj = c.generate_json_from_turns(
                        system_prompt=stage2_sys_prompt,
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
                    s2_obj = c.generate_json(
                        video_path=s2_video,
                        system_prompt=stage2_sys_prompt,
                        user_prompt=s2_prompt,
                    )
                t2 = time.time()

                think_stage2 = str(s2_obj.get("think_stage2", "")).strip()
                if len(think_stage2) < int(args.min_think_stage2):
                    msg = f"stage2 think too short: {len(think_stage2)}"
                    if strict_teacher:
                        return BuildResult(sample_id, None, None, "short_think_stage2", msg)
                    think_stage2 = "I verify the zoomed evidence and map it to the correct option before finalizing the answer."

                stage2_completion = format_answer_completion(think_stage2, gt_label)
                stage2_latency_s = round(t2 - t1, 3)

            messages: List[Dict[str, Any]] = [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": COMBINED_SYSTEM_PROMPT}],
                },
                {
                    "role": "user",
                    "content": build_stage1_user_content(
                        video_path, q_text, s1_fps
                    ),
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": stage1_completion}],
                },
            ]
            if stage1_mode == "interval":
                assert zoom_interval is not None
                assert s2_fps is not None
                assert stage2_completion is not None
                stage2_user_prompt = (
                    f"Zoom-in video clip [{zoom_interval[0]:.1f}, {zoom_interval[1]:.1f}] seconds:"
                )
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

            # Training sample: keep original source path + explicit fast/slow params.
            sample = {
                "schema_version": "open_r1.coldstart_sft.v2",
                "id": sample_id,
                "dataset_type": "cgbench",
                "problem_type": "multiple_choice",
                "video_path": video_path,
                "video_uid": video_uid,
                "duration": float(duration),
                "gt_intervals": [gt_interval],
                "stage1_mode": stage1_mode,
                "stage1_interval": stage1_interval,
                "zoomin_interval": (
                    [float(zoom_interval[0]), float(zoom_interval[1])]
                    if zoom_interval
                    else None
                ),
                "correct_answer": gt_label,
                "messages": messages,
                "hindsight_trace": {
                    "source": {
                        "qid": row.get("qid"),
                        "domain": row.get("domain"),
                        "sub_category": row.get("sub_category"),
                        "required_modality": row.get("required_modality"),
                    },
                    "teacher_media": {
                        "muted_full_video": muted_full or video_path,
                        "stage1_video": s1_video,
                        "stage2_video": s2_video,
                        "audio_policy": audio_policy,
                        "stage2_audio_policy": "long_clip_audio_cap",
                        "stage2_short_threshold_sec": stage2_short_threshold_sec,
                        "stage2_audio_max_sec": stage2_audio_max_sec,
                        "media_pipeline_mode": media_pipeline_mode,
                    },
                    "teacher_generation": {
                        "stage1_mode": stage1_mode,
                        "stage1_interval": zoom_interval,
                        "stage1_latency_s": round(t1 - t0, 3),
                        "stage2_latency_s": stage2_latency_s,
                        "gemini_model": args.gemini_model,
                        "teacher_prompt_style": args.teacher_prompt_style,
                        "stage2_input_template": args.stage2_input_template,
                        "stage1_interval_min_s": stage1_interval_min_s,
                        "stage1_interval_max_s": stage1_interval_max_s,
                    },
                },
            }

            metadata = {
                "id": sample_id,
                "video_uid": video_uid,
                "stage1_mode": stage1_mode,
                "zoomin_interval": zoom_interval,
                "teacher_stage1_video": s1_video,
                "teacher_stage2_video": s2_video,
                "audio_policy": audio_policy,
                "stage2_short_threshold_sec": stage2_short_threshold_sec,
                "stage2_audio_max_sec": stage2_audio_max_sec,
                "media_pipeline_mode": media_pipeline_mode,
                "teacher_prompt_style": args.teacher_prompt_style,
                "stage2_input_template": args.stage2_input_template,
            }
            return BuildResult(sample_id, sample, metadata, None, None)
        except Exception as e:
            return BuildResult(sample_id, None, None, "runtime_error", str(e))

    pool = (
        ThreadPoolExecutor(max_workers=max(1, int(args.concurrency)))
        if int(args.concurrency) > 1
        else None
    )

    try:
        if pool is None:
            for row in pending:
                result = process_one(row)
                if result.sample is not None:
                    writers.write(result.sample, result.metadata)
                    ckpt.mark_completed(result.sample_id)
                else:
                    ckpt.mark_failed(
                        result.sample_id,
                        result.error_code or "unknown",
                        result.error_message or "",
                    )
                ckpt.save()
        else:
            futures = {pool.submit(process_one, row): row for row in pending}
            for fut in as_completed(futures):
                result = fut.result()
                if result.sample is not None:
                    writers.write(result.sample, result.metadata)
                    ckpt.mark_completed(result.sample_id)
                else:
                    ckpt.mark_failed(
                        result.sample_id,
                        result.error_code or "unknown",
                        result.error_message or "",
                    )
                ckpt.save()
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
        writers.close()
        qc_fail_writer.close()

    print("[DONE] Build completed")
    print(f"[OUT] output_jsonl={args.output_jsonl}")
    print(f"[OUT] output_metadata_json={metadata_path}")
    print(f"[OUT] qc_fail_jsonl={qc_fail_path}")
    print(f"[OUT] checkpoint_path={ckpt_path}")
    print(f"[STATS] {json.dumps(ckpt.stats, ensure_ascii=False)}")
    print(f"[STATS] total_elapsed_s={round(time.time() - run_start_ts, 3)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
