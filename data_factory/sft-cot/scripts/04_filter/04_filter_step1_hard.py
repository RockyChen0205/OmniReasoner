#!/usr/bin/env python3
"""
Purpose: Run Step1 hard filtering per the SFT-CoT plan; supports both metadata JSON and QA-level JSONL inputs.

Main logic:
- First apply field-completeness/duration/audio-visual hard filters, then bucket candidates by video_id
- Then within each video, run exact-dup dedup and template-cap limits
- Excess samples are kept by a fixed priority; output pass/reject + checkpoint + stats

Input:
- --input_jsonl: QA-level JSONL from Step0, or FineVideo metadata JSON (array)
- --output_dir: Runtime directory (writes to `<output_dir>/step1/`)
- --config: Optional config file (yaml/json)

Output:
- [step1/pool_hard_filtered.jsonl]: Step1 passed samples
- [step1/rejects_step1.jsonl]: Step1 rejected samples with reject_reason
- [step1/checkpoint.step1.json]: Resume state
- [step1/stats/step1_stats.json]: Statistics
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

REJECT_MISSING_REQUIRED = "missing_required_field"
REJECT_DURATION = "duration_out_of_range"
REJECT_LOW_AVCORR = "low_avcorr"
REJECT_INVALID_AVCORR_RANGE = "invalid_avcorr_range"
REJECT_DUP_Q = "duplicate_question_normalized"
REJECT_TEMPLATE_CAP = "template_cap_exceeded"
REJECT_INVALID_JSON = "invalid_json_line"
REJECT_PROCESS_ERROR = "processing_error"
PASS_REASON = "pass"

FULLWIDTH_TO_ASCII = str.maketrans(
    {
        "，": ",",
        "。": ".",
        "！": "!",
        "？": "?",
        "：": ":",
        "；": ";",
    }
)
TRAILING_PUNCT = set("?!。！？.")
WS_RE = re.compile(r"\s+")
WORD_RE = re.compile(r"[A-Za-z0-9']+")
ACTIVITY_RE = re.compile(r"what is .* doing")


@dataclass
class Step1Config:
    input_jsonl: str
    output_dir: str
    config: Optional[str]
    duration_min_sec: float
    duration_max_sec: float
    avcorr_min: float
    max_same_template_per_video: int
    checkpoint_interval: int
    max_retry: int
    num_partitions: int
    workers: int
    batch_size: int
    question_word_min: int
    question_word_max: int
    answer_word_min: int
    answer_word_max: int
    resume: bool


@dataclass
class NormalizedItem:
    cursor: int
    qa_id: str
    video_id: str
    question: str
    answer: str
    duration_seconds: float
    content_parent_category: Optional[str]
    content_fine_category: Optional[str]
    scene_count: int
    asr_segment_count: int
    avcorr_mean: float
    source_sample_index: Optional[int]
    source_qa_index: Optional[int]
    source_video_id: str
    source_metadata_file: str
    question_norm: str
    question_norm_hash: str
    template_key: str
    question_word_count: int
    answer_word_count: int

    def priority_key(self, cfg: Step1Config) -> Tuple[int, int, int, str]:
        normal_q = cfg.question_word_min <= self.question_word_count <= cfg.question_word_max
        normal_a = cfg.answer_word_min <= self.answer_word_count <= cfg.answer_word_max
        normal_len = normal_q and normal_a
        return (
            0 if normal_len else 1,
            -self.asr_segment_count,
            -self.scene_count,
            self.qa_id,
        )


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=str(path.parent), delete=False
    ) as tmp:
        json.dump(obj, tmp, ensure_ascii=False, indent=2)
        tmp.write("\n")
        tmp_path = Path(tmp.name)
    os.replace(tmp_path, path)


def parse_json_with_retry(text: str, max_retry: int) -> Tuple[Optional[Any], Optional[str]]:
    last_err = None
    for _ in range(max_retry + 1):
        try:
            return json.loads(text), None
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)
            time.sleep(0.01)
    return None, last_err


def to_float(v: Any) -> Optional[float]:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        try:
            return float(v.strip())
        except ValueError:
            return None
    return None


def to_int(v: Any) -> Optional[int]:
    if v is None:
        return None
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return int(v)
    if isinstance(v, str):
        try:
            return int(v.strip())
        except ValueError:
            return None
    return None


def normalize_question(question: str) -> str:
    s = (question or "").strip().translate(FULLWIDTH_TO_ASCII).lower()
    s = WS_RE.sub(" ", s)
    while s and s[-1] in TRAILING_PUNCT:
        s = s[:-1].rstrip()
    return s


def question_hash(question_norm: str) -> str:
    return hashlib.sha1(question_norm.encode("utf-8")).hexdigest()[:16]


def infer_template_key(question_norm: str) -> str:
    q = question_norm
    if "what color" in q or q.startswith("which color"):
        return "what_color_*"
    if q.startswith("how many") or " how many " in q:
        return "how_many_*"
    if ACTIVITY_RE.search(q):
        return "what_is_*_doing"
    if q.startswith("when ") or " when " in q:
        return "when_*"
    if q.startswith("where ") or " where " in q:
        return "where_*"
    if q.startswith("who ") or " who " in q:
        return "who_*"
    return "other"


def count_words(text: str) -> int:
    return len(WORD_RE.findall(text or ""))


def hash_to_partition(video_id: str, num_partitions: int) -> int:
    h = hashlib.md5(video_id.encode("utf-8")).hexdigest()
    return int(h, 16) % num_partitions


def compute_avcorr_mean_from_scenes(scenes: Any) -> Optional[float]:
    if not isinstance(scenes, list):
        return None
    vals: List[float] = []
    for scene in scenes:
        if not isinstance(scene, dict):
            continue
        val = to_float(scene.get("audioVisualCorrelation"))
        if val is not None:
            vals.append(val)
    if not vals:
        return None
    return sum(vals) / len(vals)


def iter_object_texts_from_array(path: str, chunk_size: int = 1 << 20) -> Iterator[str]:
    started = False
    in_obj = False
    in_str = False
    esc = False
    depth = 0
    obj_chars: List[str] = []

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            for ch in chunk:
                if not started:
                    if ch == "[":
                        started = True
                    continue
                if not in_obj:
                    if ch.isspace() or ch == ",":
                        continue
                    if ch == "]":
                        return
                    if ch == "{":
                        in_obj = True
                        in_str = False
                        esc = False
                        depth = 1
                        obj_chars = ["{"]
                    continue

                obj_chars.append(ch)
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                    continue

                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        yield "".join(obj_chars)
                        in_obj = False
                        obj_chars = []

    if in_obj and obj_chars:
        yield "".join(obj_chars)


def load_config_file(path: Optional[str]) -> Dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"config 不存在: {path}")
    text = p.read_text(encoding="utf-8")

    if p.suffix.lower() == ".json":
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else {}

    try:
        import yaml  # type: ignore

        obj = yaml.safe_load(text)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        out: Dict[str, Any] = {}
        for line in text.splitlines():
            s = line.strip()
            if not s or s.startswith("#") or ":" not in s:
                continue
            k, v = s.split(":", 1)
            out[k.strip()] = v.strip().strip("'").strip('"')
        return out


def pick_arg_value(cli_value: Any, cfg_obj: Dict[str, Any], key: str, default: Any) -> Any:
    if cli_value is not None:
        return cli_value
    if key in cfg_obj:
        return cfg_obj[key]
    return default


def make_qa_id(video_id: str, qa_index: Optional[int], fallback_cursor: int) -> str:
    if video_id and qa_index is not None:
        return f"{video_id}::q{qa_index}"
    return f"line:{fallback_cursor}"


def resolve_step_output_dir(output_dir: str, step_name: str = "step1") -> Path:
    base = Path(output_dir)
    if base.name == step_name:
        return base
    return base / step_name


def flatten_video_to_qa_rows(video_obj: Dict[str, Any], metadata_basename: str) -> Iterable[Dict[str, Any]]:
    cm = video_obj.get("content_metadata") if isinstance(video_obj.get("content_metadata"), dict) else {}
    qas = cm.get("qAndA") if isinstance(cm.get("qAndA"), list) else []
    scenes = cm.get("scenes") if isinstance(cm.get("scenes"), list) else None
    asr = video_obj.get("timecoded_text_to_speech")

    video_id = str(video_obj.get("original_json_filename", "")).replace(".json", "")
    if not video_id:
        video_id = str(video_obj.get("video_id", ""))

    for qa_idx, qa in enumerate(qas):
        qa_obj = qa if isinstance(qa, dict) else {}
        yield {
            "qa_id": make_qa_id(video_id, qa_idx, qa_idx + 1),
            "video_id": video_id,
            "question": qa_obj.get("question", ""),
            "answer": qa_obj.get("answer", ""),
            "duration_seconds": video_obj.get("duration_seconds"),
            "content_parent_category": video_obj.get("content_parent_category"),
            "content_fine_category": video_obj.get("content_fine_category"),
            "scene_count": len(scenes) if isinstance(scenes, list) else None,
            "asr_segment_count": len(asr) if isinstance(asr, list) else None,
            "avcorr_mean": video_obj.get("avcorr_mean"),
            "source_sample_index": video_obj.get("_sample_index"),
            "source_qa_index": qa_idx,
            "source_video_id": video_id,
            "source_metadata_file": metadata_basename,
            "scenes": scenes,
            "timecoded_text_to_speech": asr,
        }


def normalize_input_row(raw: Dict[str, Any], cursor: int, metadata_basename: str) -> Tuple[Optional[NormalizedItem], Optional[str], Optional[str]]:
    source = raw.get("source") if isinstance(raw.get("source"), dict) else {}
    qa = raw.get("qa") if isinstance(raw.get("qa"), dict) else {}
    meta = raw.get("meta") if isinstance(raw.get("meta"), dict) else {}

    question = str(raw.get("question", qa.get("question", "")) or "")
    answer = str(raw.get("answer", qa.get("answer", "")) or "")
    duration_seconds = to_float(raw.get("duration_seconds", meta.get("duration_seconds")))
    content_parent_category = raw.get("content_parent_category", meta.get("content_parent_category"))
    content_fine_category = raw.get("content_fine_category", meta.get("content_fine_category"))

    video_id = str(
        raw.get("video_id")
        or raw.get("source_video_id")
        or source.get("video_id")
        or str(raw.get("original_json_filename", "")).replace(".json", "")
        or ""
    )
    source_sample_index = to_int(raw.get("source_sample_index", source.get("sample_index", raw.get("_sample_index"))))
    source_qa_index = to_int(raw.get("source_qa_index", source.get("qa_index", raw.get("q_idx"))))
    source_video_id = str(raw.get("source_video_id", source.get("video_id", video_id)) or "")
    source_metadata_file = str(
        raw.get("source_metadata_file", source.get("metadata_file", metadata_basename)) or metadata_basename
    )

    scenes_obj = raw.get("scenes")
    if scenes_obj is None and isinstance(raw.get("content_metadata"), dict):
        scenes_obj = raw.get("content_metadata", {}).get("scenes")
    if scenes_obj is None and "scenes" in meta:
        scenes_obj = meta.get("scenes")

    asr_obj = raw.get("timecoded_text_to_speech")
    if asr_obj is None and "asr_segments" in raw:
        asr_obj = raw.get("asr_segments")
    if asr_obj is None and "timecoded_text_to_speech" in meta:
        asr_obj = meta.get("timecoded_text_to_speech")

    scene_count = to_int(raw.get("scene_count", meta.get("scene_count")))
    if scene_count is None and isinstance(scenes_obj, list):
        scene_count = len(scenes_obj)
    asr_segment_count = to_int(raw.get("asr_segment_count", meta.get("asr_segment_count")))
    if asr_segment_count is None and isinstance(asr_obj, list):
        asr_segment_count = len(asr_obj)

    avcorr_mean = to_float(raw.get("avcorr_mean", meta.get("avcorr_mean")))
    if avcorr_mean is None:
        avcorr_mean = compute_avcorr_mean_from_scenes(scenes_obj)

    missing_fields: List[str] = []
    if not question.strip():
        missing_fields.append("question")
    if not answer.strip():
        missing_fields.append("answer")
    if duration_seconds is None:
        missing_fields.append("duration_seconds")
    if scene_count is None or scene_count <= 0:
        missing_fields.append("scenes")
    if asr_segment_count is None or asr_segment_count <= 0:
        missing_fields.append("timecoded_text_to_speech")
    if avcorr_mean is None:
        missing_fields.append("avcorr_mean")
    if source_sample_index is None:
        missing_fields.append("source_sample_index")
    if source_qa_index is None:
        missing_fields.append("source_qa_index")
    if not source_video_id:
        missing_fields.append("source_video_id")
    if not video_id:
        missing_fields.append("video_id")

    if missing_fields:
        return None, REJECT_MISSING_REQUIRED, ",".join(missing_fields)

    q_norm = normalize_question(question)
    q_hash = question_hash(q_norm)
    qa_id = str(raw.get("qa_id", raw.get("sample_id", make_qa_id(video_id, source_qa_index, cursor))) or "")
    question_word_count = count_words(question)
    answer_word_count = count_words(answer)

    item = NormalizedItem(
        cursor=cursor,
        qa_id=qa_id,
        video_id=video_id,
        question=question,
        answer=answer,
        duration_seconds=float(duration_seconds),
        content_parent_category=content_parent_category,
        content_fine_category=content_fine_category,
        scene_count=int(scene_count),
        asr_segment_count=int(asr_segment_count),
        avcorr_mean=float(avcorr_mean),
        source_sample_index=source_sample_index,
        source_qa_index=source_qa_index,
        source_video_id=source_video_id,
        source_metadata_file=source_metadata_file,
        question_norm=q_norm,
        question_norm_hash=q_hash,
        template_key=infer_template_key(q_norm),
        question_word_count=question_word_count,
        answer_word_count=answer_word_count,
    )
    return item, None, None


def build_output_record(
    item: Optional[NormalizedItem],
    cursor: int,
    status: str,
    reason: str,
    detail: Optional[str],
    fallback: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    fallback = fallback or {}
    qa_id = item.qa_id if item else str(fallback.get("qa_id", f"line:{cursor}"))
    video_id = item.video_id if item else str(fallback.get("video_id", ""))
    question = item.question if item else str(fallback.get("question", ""))
    answer = item.answer if item else str(fallback.get("answer", ""))
    duration_seconds = item.duration_seconds if item else fallback.get("duration_seconds")
    content_parent_category = (
        item.content_parent_category if item else fallback.get("content_parent_category")
    )
    content_fine_category = (
        item.content_fine_category if item else fallback.get("content_fine_category")
    )
    scene_count = item.scene_count if item else fallback.get("scene_count")
    asr_segment_count = item.asr_segment_count if item else fallback.get("asr_segment_count")
    avcorr_mean = item.avcorr_mean if item else fallback.get("avcorr_mean")
    source_sample_index = item.source_sample_index if item else fallback.get("source_sample_index")
    source_qa_index = item.source_qa_index if item else fallback.get("source_qa_index")
    source_video_id = item.source_video_id if item else str(fallback.get("source_video_id", video_id))
    source_metadata_file = (
        item.source_metadata_file if item else str(fallback.get("source_metadata_file", "metadata.json"))
    )
    q_norm = item.question_norm if item else normalize_question(question)
    q_hash = item.question_norm_hash if item else question_hash(q_norm) if q_norm else ""
    template_key = item.template_key if item else infer_template_key(q_norm) if q_norm else "other"

    return {
        "qa_id": qa_id,
        "video_id": video_id,
        "question": question,
        "answer": answer,
        "duration_seconds": duration_seconds,
        "content_parent_category": content_parent_category,
        "content_fine_category": content_fine_category,
        "scene_count": scene_count,
        "asr_segment_count": asr_segment_count,
        "avcorr_mean": avcorr_mean,
        "score_breakdown": {},
        "source_sample_index": source_sample_index,
        "source_qa_index": source_qa_index,
        "source_video_id": source_video_id,
        "source_metadata_file": source_metadata_file,
        "step1": {
            "status": status,
            "reject_reason": reason if status == "reject" else None,
            "reason": reason,
            "reject_detail": detail,
            "question_norm": q_norm,
            "question_norm_hash": q_hash,
            "template_key": template_key,
        },
        "trace": {
            "step_name": "step1_hard_filter",
            "input_cursor": cursor,
            "processed_at": utc_now_iso(),
        },
    }


class Step1Runner:
    def __init__(self, cfg: Step1Config) -> None:
        self.cfg = cfg
        self.output_dir = resolve_step_output_dir(cfg.output_dir, "step1")
        self.tmp_dir = self.output_dir / ".tmp_step1"
        self.stats_dir = self.output_dir / "stats"
        self.pass_path = self.output_dir / "pool_hard_filtered.jsonl"
        self.reject_path = self.output_dir / "rejects_step1.jsonl"
        self.ckpt_path = self.output_dir / "checkpoint.step1.json"
        self.stats_path = self.stats_dir / "step1_stats.json"

        self.metadata_basename = os.path.basename(cfg.input_jsonl)
        self.state: Dict[str, Any] = {
            "step_name": "step1_hard_filter",
            "protocol_version": "sft-cot-v1",
            "input_jsonl": cfg.input_jsonl,
            "step_output_dir": str(self.output_dir),
            "stage": "partitioning",
            "updated_at": utc_now_iso(),
            "partitioning": {
                "last_cursor": 0,
                "processed_count": 0,
                "basic_pass_count": 0,
                "reject_by_reason": {},
            },
            "selection": {
                "next_partition_idx": 0,
                "pass_count": 0,
                "template_pass_by_key": {},
            },
        }

    def _save_checkpoint(self) -> None:
        self.state["updated_at"] = utc_now_iso()
        atomic_write_json(self.ckpt_path, self.state)

    def _load_checkpoint(self) -> None:
        with self.ckpt_path.open("r", encoding="utf-8") as f:
            self.state = json.load(f)

    def _prepare_output(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.stats_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)

        if self.cfg.resume:
            if not self.ckpt_path.exists():
                if self.pass_path.exists() or self.reject_path.exists():
                    raise RuntimeError(
                        "resume=true 但 checkpoint.step1.json 不存在，且输出文件已存在。"
                    )
                return
            self._load_checkpoint()
            return

        for p in [self.pass_path, self.reject_path, self.ckpt_path, self.stats_path]:
            if p.exists():
                raise RuntimeError(f"输出文件已存在: {p}。如需续跑请使用 --resume。")

    def _is_json_array_input(self) -> bool:
        with open(self.cfg.input_jsonl, "r", encoding="utf-8", errors="replace") as f:
            while True:
                ch = f.read(1)
                if ch == "":
                    return False
                if ch.isspace():
                    continue
                return ch == "["

    def _iter_input_rows(self, start_cursor: int) -> Iterator[Tuple[int, Optional[Dict[str, Any]], Optional[str]]]:
        cursor = 0
        if not self._is_json_array_input():
            with open(self.cfg.input_jsonl, "r", encoding="utf-8") as fin:
                for line in fin:
                    s = line.strip()
                    if not s:
                        continue
                    cursor += 1
                    if cursor <= start_cursor:
                        continue
                    obj, err = parse_json_with_retry(s, self.cfg.max_retry)
                    if err is not None:
                        yield cursor, None, err
                    elif not isinstance(obj, dict):
                        yield cursor, None, "line is not a json object"
                    else:
                        yield cursor, obj, None
            return

        for obj_text in iter_object_texts_from_array(self.cfg.input_jsonl):
            video_obj, err = parse_json_with_retry(obj_text, self.cfg.max_retry)
            if err is not None:
                cursor += 1
                if cursor <= start_cursor:
                    continue
                yield cursor, None, err
                continue
            if not isinstance(video_obj, dict):
                cursor += 1
                if cursor <= start_cursor:
                    continue
                yield cursor, None, "video item is not a json object"
                continue

            for qa_row in flatten_video_to_qa_rows(video_obj, self.metadata_basename):
                cursor += 1
                if cursor <= start_cursor:
                    continue
                yield cursor, qa_row, None

    def _partition_path(self, idx: int) -> Path:
        return self.tmp_dir / f"part_{idx:04d}.jsonl"

    def _run_partitioning_stage(self) -> None:
        part_state = self.state["partitioning"]
        start_cursor = int(part_state.get("last_cursor", 0))
        reject_counter = Counter(part_state.get("reject_by_reason", {}))
        processed_count = int(part_state.get("processed_count", 0))
        basic_pass_count = int(part_state.get("basic_pass_count", 0))

        handles: Dict[int, Any] = {}
        processed_since_ckpt = 0

        with open(self.reject_path, "a", encoding="utf-8") as frej:
            try:
                for cursor, row, err in self._iter_input_rows(start_cursor):
                    processed_count += 1
                    processed_since_ckpt += 1
                    part_state["last_cursor"] = cursor

                    if err is not None:
                        reject_counter[REJECT_INVALID_JSON] += 1
                        record = build_output_record(
                            item=None,
                            cursor=cursor,
                            status="reject",
                            reason=REJECT_INVALID_JSON,
                            detail=err,
                        )
                        frej.write(json.dumps(record, ensure_ascii=False) + "\n")
                    else:
                        try:
                            item, reject_reason, reject_detail = normalize_input_row(
                                row or {}, cursor, self.metadata_basename
                            )
                        except Exception as exc:  # noqa: BLE001
                            reject_counter[REJECT_PROCESS_ERROR] += 1
                            record = build_output_record(
                                item=None,
                                cursor=cursor,
                                status="reject",
                                reason=REJECT_PROCESS_ERROR,
                                detail=str(exc),
                                fallback=row,
                            )
                            frej.write(json.dumps(record, ensure_ascii=False) + "\n")
                            if processed_since_ckpt >= self.cfg.checkpoint_interval:
                                part_state["processed_count"] = processed_count
                                part_state["basic_pass_count"] = basic_pass_count
                                part_state["reject_by_reason"] = dict(reject_counter)
                                self._save_checkpoint()
                                processed_since_ckpt = 0
                            continue

                        if item is None:
                            reason = reject_reason or REJECT_MISSING_REQUIRED
                            reject_counter[reason] += 1
                            record = build_output_record(
                                item=None,
                                cursor=cursor,
                                status="reject",
                                reason=reason,
                                detail=reject_detail,
                                fallback=row,
                            )
                            frej.write(json.dumps(record, ensure_ascii=False) + "\n")
                        elif (
                            item.duration_seconds < self.cfg.duration_min_sec
                            or item.duration_seconds > self.cfg.duration_max_sec
                        ):
                            reject_counter[REJECT_DURATION] += 1
                            record = build_output_record(
                                item=item,
                                cursor=cursor,
                                status="reject",
                                reason=REJECT_DURATION,
                                detail=(
                                    f"duration_seconds={item.duration_seconds}"
                                    f",expected=[{self.cfg.duration_min_sec},{self.cfg.duration_max_sec}]"
                                ),
                            )
                            frej.write(json.dumps(record, ensure_ascii=False) + "\n")
                        elif item.avcorr_mean < 0.0 or item.avcorr_mean > 1.0:
                            reject_counter[REJECT_INVALID_AVCORR_RANGE] += 1
                            record = build_output_record(
                                item=item,
                                cursor=cursor,
                                status="reject",
                                reason=REJECT_INVALID_AVCORR_RANGE,
                                detail=f"avcorr_mean={item.avcorr_mean},expected=[0,1]",
                            )
                            frej.write(json.dumps(record, ensure_ascii=False) + "\n")
                        elif item.avcorr_mean < self.cfg.avcorr_min:
                            reject_counter[REJECT_LOW_AVCORR] += 1
                            record = build_output_record(
                                item=item,
                                cursor=cursor,
                                status="reject",
                                reason=REJECT_LOW_AVCORR,
                                detail=f"avcorr_mean={item.avcorr_mean},min={self.cfg.avcorr_min}",
                            )
                            frej.write(json.dumps(record, ensure_ascii=False) + "\n")
                        else:
                            part_idx = hash_to_partition(item.video_id, self.cfg.num_partitions)
                            if part_idx not in handles:
                                handles[part_idx] = open(
                                    self._partition_path(part_idx), "a", encoding="utf-8"
                                )
                            handles[part_idx].write(json.dumps(item.__dict__, ensure_ascii=False) + "\n")
                            basic_pass_count += 1

                    if processed_since_ckpt >= self.cfg.checkpoint_interval:
                        part_state["processed_count"] = processed_count
                        part_state["basic_pass_count"] = basic_pass_count
                        part_state["reject_by_reason"] = dict(reject_counter)
                        self._save_checkpoint()
                        processed_since_ckpt = 0
            finally:
                for fh in handles.values():
                    fh.close()

        part_state["processed_count"] = processed_count
        part_state["basic_pass_count"] = basic_pass_count
        part_state["reject_by_reason"] = dict(reject_counter)
        self.state["stage"] = "selection"
        self._save_checkpoint()

    def _load_partition_items(self, part_idx: int) -> Dict[str, List[NormalizedItem]]:
        part_path = self._partition_path(part_idx)
        by_video: Dict[str, List[NormalizedItem]] = defaultdict(list)
        if not part_path.exists():
            return by_video
        with open(part_path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                item = NormalizedItem(**obj)
                by_video[item.video_id].append(item)
        return by_video

    def _select_for_video(
        self, video_items: List[NormalizedItem]
    ) -> Tuple[List[NormalizedItem], List[Tuple[NormalizedItem, str, str]]]:
        rejects: List[Tuple[NormalizedItem, str, str]] = []
        by_qnorm: Dict[str, List[NormalizedItem]] = defaultdict(list)
        for item in video_items:
            by_qnorm[item.question_norm].append(item)

        dedup_kept: List[NormalizedItem] = []
        for _, items in by_qnorm.items():
            sorted_items = sorted(items, key=lambda x: x.priority_key(self.cfg))
            keep = sorted_items[0]
            dedup_kept.append(keep)
            for rej in sorted_items[1:]:
                rejects.append(
                    (
                        rej,
                        REJECT_DUP_Q,
                        f"kept_qa_id={keep.qa_id},qnorm_hash={keep.question_norm_hash}",
                    )
                )

        by_template: Dict[str, List[NormalizedItem]] = defaultdict(list)
        for item in dedup_kept:
            by_template[item.template_key].append(item)

        final_pass: List[NormalizedItem] = []
        for _, items in by_template.items():
            sorted_items = sorted(items, key=lambda x: x.priority_key(self.cfg))
            keep = sorted_items[: self.cfg.max_same_template_per_video]
            overflow = sorted_items[self.cfg.max_same_template_per_video :]
            final_pass.extend(keep)
            for rej in overflow:
                keeps = ",".join(x.qa_id for x in keep)
                rejects.append(
                    (
                        rej,
                        REJECT_TEMPLATE_CAP,
                        (
                            f"template_key={rej.template_key},"
                            f"cap={self.cfg.max_same_template_per_video},kept_qa_ids={keeps}"
                        ),
                    )
                )

        final_pass.sort(key=lambda x: x.priority_key(self.cfg))
        return final_pass, rejects

    def _run_selection_stage(self) -> None:
        select_state = self.state["selection"]
        next_idx = int(select_state.get("next_partition_idx", 0))
        pass_count = int(select_state.get("pass_count", 0))
        template_pass_by_key = Counter(select_state.get("template_pass_by_key", {}))
        reject_counter = Counter(self.state["partitioning"].get("reject_by_reason", {}))

        with (
            open(self.pass_path, "a", encoding="utf-8") as fpass,
            open(self.reject_path, "a", encoding="utf-8") as frej,
        ):
            for part_idx in range(next_idx, self.cfg.num_partitions):
                by_video = self._load_partition_items(part_idx)
                for _, video_items in by_video.items():
                    keep_items, reject_items = self._select_for_video(video_items)

                    for item in keep_items:
                        template_pass_by_key[item.template_key] += 1
                        pass_count += 1
                        record = build_output_record(
                            item=item,
                            cursor=item.cursor,
                            status="pass",
                            reason=PASS_REASON,
                            detail=None,
                        )
                        fpass.write(json.dumps(record, ensure_ascii=False) + "\n")

                    for item, reason, detail in reject_items:
                        reject_counter[reason] += 1
                        record = build_output_record(
                            item=item,
                            cursor=item.cursor,
                            status="reject",
                            reason=reason,
                            detail=detail,
                        )
                        frej.write(json.dumps(record, ensure_ascii=False) + "\n")

                select_state["next_partition_idx"] = part_idx + 1
                select_state["pass_count"] = pass_count
                select_state["template_pass_by_key"] = dict(template_pass_by_key)
                self.state["partitioning"]["reject_by_reason"] = dict(reject_counter)
                self._save_checkpoint()

                part_path = self._partition_path(part_idx)
                if part_path.exists():
                    part_path.unlink()

        self.state["stage"] = "done"
        select_state["pass_count"] = pass_count
        select_state["template_pass_by_key"] = dict(template_pass_by_key)
        self.state["partitioning"]["reject_by_reason"] = dict(reject_counter)
        self._save_checkpoint()

    def _save_stats(self) -> None:
        part_state = self.state["partitioning"]
        select_state = self.state["selection"]

        processed_count = int(part_state.get("processed_count", 0))
        pass_count = int(select_state.get("pass_count", 0))
        reject_by_reason = Counter(part_state.get("reject_by_reason", {}))
        reject_count = int(sum(reject_by_reason.values()))

        stats = {
            "step_name": "step1_hard_filter",
            "protocol_version": "sft-cot-v1",
            "input_jsonl": self.cfg.input_jsonl,
            "stage": self.state.get("stage"),
            "processed_count": processed_count,
            "pass_count": pass_count,
            "reject_count": reject_count,
            "pass_rate": (pass_count / processed_count) if processed_count else 0.0,
            "reject_by_reason": dict(reject_by_reason),
            "template_pass_by_key": select_state.get("template_pass_by_key", {}),
            "config": {
                "duration_min_sec": self.cfg.duration_min_sec,
                "duration_max_sec": self.cfg.duration_max_sec,
                "avcorr_min": self.cfg.avcorr_min,
                "max_same_template_per_video": self.cfg.max_same_template_per_video,
                "checkpoint_interval": self.cfg.checkpoint_interval,
                "max_retry": self.cfg.max_retry,
                "num_partitions": self.cfg.num_partitions,
                "workers": self.cfg.workers,
                "batch_size": self.cfg.batch_size,
                "question_word_min": self.cfg.question_word_min,
                "question_word_max": self.cfg.question_word_max,
                "answer_word_min": self.cfg.answer_word_min,
                "answer_word_max": self.cfg.answer_word_max,
            },
            "updated_at": utc_now_iso(),
        }
        atomic_write_json(self.stats_path, stats)

    def run(self) -> None:
        self._prepare_output()

        stage = str(self.state.get("stage", "partitioning"))
        if stage == "partitioning":
            self._run_partitioning_stage()
        stage = str(self.state.get("stage", "selection"))
        if stage == "selection":
            self._run_selection_stage()

        self._save_stats()

        select_state = self.state["selection"]
        reject_by_reason = Counter(self.state["partitioning"].get("reject_by_reason", {}))
        pass_count = int(select_state.get("pass_count", 0))
        reject_count = int(sum(reject_by_reason.values()))
        print(f"[DONE] step1 completed. pass={pass_count}, reject={reject_count}")
        print(f"[OUT] pass={self.pass_path}")
        print(f"[OUT] reject={self.reject_path}")
        print(f"[OUT] checkpoint={self.ckpt_path}")
        print(f"[OUT] stats={self.stats_path}")


def parse_args() -> Step1Config:
    parser = argparse.ArgumentParser(description="Step1 hard filter for SFT-CoT pipeline")
    parser.add_argument("--input_jsonl", type=str, required=True, help="Input QA-level JSONL or metadata JSON")
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Run output root directory (artifacts will be written to <output_dir>/step1)",
    )
    parser.add_argument("--config", type=str, default=None, help="Optional yaml/json config")
    parser.add_argument("--duration_min_sec", type=float, default=None, help="Min allowed duration")
    parser.add_argument("--duration_max_sec", type=float, default=None, help="Max allowed duration")
    parser.add_argument("--avcorr_min", type=float, default=None, help="Min allowed avcorr_mean")
    parser.add_argument("--max_same_template_per_video", type=int, default=None, help="Template cap per video")
    parser.add_argument("--checkpoint_interval", type=int, default=None, help="Save checkpoint every N records")
    parser.add_argument("--max_retry", type=int, default=None, help="JSON parse retry count")
    parser.add_argument("--num_partitions", type=int, default=None, help="Temporary bucket count")
    parser.add_argument("--workers", type=int, default=16, help="Reserved for future parallelism")
    parser.add_argument("--batch_size", type=int, default=512, help="Reserved for future parallelism")
    parser.add_argument("--question_word_min", type=int, default=None, help="Normal question min words")
    parser.add_argument("--question_word_max", type=int, default=None, help="Normal question max words")
    parser.add_argument("--answer_word_min", type=int, default=None, help="Normal answer min words")
    parser.add_argument("--answer_word_max", type=int, default=None, help="Normal answer max words")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint.step1.json")
    args = parser.parse_args()

    cfg_obj = load_config_file(args.config)

    duration_min_sec = float(pick_arg_value(args.duration_min_sec, cfg_obj, "duration_min_sec", 60.0))
    duration_max_sec = float(pick_arg_value(args.duration_max_sec, cfg_obj, "duration_max_sec", 1800.0))
    avcorr_min = float(pick_arg_value(args.avcorr_min, cfg_obj, "avcorr_min", 0.6))
    max_same_template_per_video = int(
        pick_arg_value(args.max_same_template_per_video, cfg_obj, "max_same_template_per_video", 2)
    )
    checkpoint_interval = int(pick_arg_value(args.checkpoint_interval, cfg_obj, "checkpoint_interval", 500))
    max_retry = int(pick_arg_value(args.max_retry, cfg_obj, "max_retry", 2))
    num_partitions = int(pick_arg_value(args.num_partitions, cfg_obj, "num_partitions", 256))
    question_word_min = int(pick_arg_value(args.question_word_min, cfg_obj, "question_word_min", 5))
    question_word_max = int(pick_arg_value(args.question_word_max, cfg_obj, "question_word_max", 40))
    answer_word_min = int(pick_arg_value(args.answer_word_min, cfg_obj, "answer_word_min", 1))
    answer_word_max = int(pick_arg_value(args.answer_word_max, cfg_obj, "answer_word_max", 30))

    return Step1Config(
        input_jsonl=args.input_jsonl,
        output_dir=args.output_dir,
        config=args.config,
        duration_min_sec=duration_min_sec,
        duration_max_sec=duration_max_sec,
        avcorr_min=avcorr_min,
        max_same_template_per_video=max_same_template_per_video,
        checkpoint_interval=max(checkpoint_interval, 1),
        max_retry=max(max_retry, 0),
        num_partitions=max(num_partitions, 1),
        workers=max(args.workers, 1),
        batch_size=max(args.batch_size, 1),
        question_word_min=max(question_word_min, 1),
        question_word_max=max(question_word_max, 1),
        answer_word_min=max(answer_word_min, 1),
        answer_word_max=max(answer_word_max, 1),
        resume=bool(args.resume),
    )


def main() -> None:
    cfg = parse_args()
    runner = Step1Runner(cfg)
    runner.run()


if __name__ == "__main__":
    main()
