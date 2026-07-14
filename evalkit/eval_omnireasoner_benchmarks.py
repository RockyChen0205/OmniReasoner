#!/usr/bin/env python3
"""
用途: 使用 omnireasoner_infer 评测 OmniBench、OmniVideoBench、Daily-Omni、LVOmniBench 与 TraceAV-Bench。

主要逻辑:
- 读取 benchmark QA JSON / JSONL / Parquet，并归一化为逐题 MCQ 样本
- 调用 OmniReasonerInfer 两阶段推理接口生成答案
- 增量写入 predictions.jsonl，单独维护 checkpoint/report
- 按题型、视频类别、音频类型、时长等字段汇总 accuracy

输入:
- --benchmark: omnibench、omnivideobench、dailyomni、lvomnibench 或 traceavbench
- --input_file: benchmark QA JSON / Parquet
- --video_dir: benchmark 视频目录
- --model_path: v2-700 等 OmniReasoner checkpoint
- --output_dir: 输出目录

输出:
- predictions.jsonl: 逐题预测、轨迹和判分结果
- checkpoint.json: 断点续跑状态
- report.json: 汇总准确率与分桶统计
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


BENCHMARK_DEFAULTS = {
    "omnivideobench": {
        "input_file": Path("/path/to/OmniVideoBench/data.parquet"),
        "video_dir": Path("/path/to/OmniVideoBench/videos"),
    },
    "dailyomni": {
        "input_file": Path("/path/to/Daily-Omni/qa.json"),
        "video_dir": Path("/path/to/Daily-Omni/Videos"),
    },
    "lvomnibench": {
        "input_file": Path("/path/to/LVOmniBench/data.json"),
        "video_dir": Path("/path/to/LVOmniBench/videos"),
    },
    "traceavbench": {
        "input_file": Path("/path/to/TraceAV-Bench/data"),
        "video_dir": Path("/path/to/datasets"),
    },
    "omnibench": {
        "input_file": Path("/path/to/OmniBench/data"),
        "video_dir": Path("/path/to/OmniBench/media"),
    },
}

OPTION_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
TRACEAV_MAPPING_FILE = "video_name_mapping.jsonl"


@dataclass
class BenchmarkItem:
    sample_id: str
    benchmark: str
    item_index: int
    video_key: str
    video_path: str
    question: str
    options: List[str]
    correct_answer: str
    metadata: Dict[str, Any]
    image_path: str = ""
    audio_path: str = ""


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _plain_value(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "tolist"):
        return _plain_value(value.tolist())
    if isinstance(value, dict):
        return {str(k): _plain_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_value(v) for v in value]
    if isinstance(value, float) and value != value:
        return None
    return value


def _coerce_list(value: Any) -> List[Any]:
    value = _plain_value(value)
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("[") or stripped.startswith("{"):
            try:
                parsed = json.loads(stripped)
                return parsed if isinstance(parsed, list) else [parsed]
            except json.JSONDecodeError:
                pass
        return [value]
    return [value]


def _split_option_string(value: str) -> List[str]:
    matches = re.findall(
        r"([A-Z][\.\):、]\s*.*?)(?=\s+[A-Z][\.\):、]\s*|\Z)",
        str(value or "").strip(),
        flags=re.DOTALL,
    )
    return [match.strip() for match in matches]


def _choice_options(value: Any) -> List[str]:
    value = _json_loads_maybe(value)
    if isinstance(value, str):
        split = _split_option_string(value)
        raw_options = split if split else [value]
    else:
        raw_options = [str(option) for option in _coerce_list(value)]

    options: List[str] = []
    for idx, option in enumerate(raw_options):
        text = str(option).strip()
        if not text:
            continue
        if re.match(r"^\(?[A-Z]\)?[\.\):、]", text):
            options.append(text)
        else:
            options.append(f"{OPTION_LETTERS[idx]}. {text}")
    return options


def _json_loads_maybe(value: Any) -> Any:
    value = _plain_value(value)
    if isinstance(value, str):
        stripped = value.strip()
        if stripped and stripped[0] in "[{":
            try:
                return json.loads(stripped)
            except json.JSONDecodeError:
                return value
    return value


def _read_parquet_records(path: Path) -> List[Dict[str, Any]]:
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError(
            "Reading parquet input requires pandas and a parquet engine "
            "(pyarrow or fastparquet) in the server environment."
        ) from exc

    frame = pd.read_parquet(path)
    records = frame.to_dict(orient="records")
    return [_plain_value(record) for record in records]


def _read_table_records(path: Path) -> List[Dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        data = _read_json(path)
        if not isinstance(data, list):
            raise ValueError(f"Expected list JSON in {path}")
        return [_plain_value(row) for row in data]
    if suffix in {".jsonl", ".ndjson"}:
        return _read_jsonl(path)
    if suffix == ".parquet":
        return _read_parquet_records(path)
    raise ValueError(f"Unsupported input file suffix for {path}")


def _append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        f.flush()


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    tmp_path.replace(path)


def _acquire_output_lock(output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    lock_file = (output_dir / "run.lock").open("w")
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        lock_file.close()
        raise RuntimeError(f"another eval process is already using {output_dir}") from exc
    return lock_file


def _load_checkpoint(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {"next_index": 0}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _reset_outputs(paths: Iterable[Path]) -> None:
    for path in paths:
        if path.exists():
            path.unlink()


def strip_option_prefix(text: str) -> str:
    value = str(text or "").strip()
    return re.sub(r"^\(?[A-Z]\)?(?:[\.\):、]\s*|\s+)", "", value).strip()


def normalize_answer_letter(answer: Any, options: Optional[List[str]] = None) -> str:
    value = str(answer or "").strip().upper()
    match = re.match(r"^\(?([A-Z])\)?(?:[\.\):、]|\s|$)", value)
    if match:
        return match.group(1)

    if options:
        normalized_answer = strip_option_prefix(str(answer)).casefold()
        for idx, option in enumerate(options):
            if strip_option_prefix(option).casefold() == normalized_answer:
                return OPTION_LETTERS[idx]
    return ""


def normalize_answer_letters(answer: Any, options: Optional[List[str]] = None) -> str:
    value = _json_loads_maybe(answer)
    raw_values = value if isinstance(value, list) else _coerce_list(value)
    letters: List[str] = []
    for raw_value in raw_values:
        letter = normalize_answer_letter(raw_value, options)
        if letter:
            letters.append(letter)
    return ",".join(sorted(set(letters)))


def option_letters(options: List[str]) -> str:
    letters = []
    for idx, option in enumerate(options):
        match = re.match(r"^\s*\(?([A-Z])\)?[\.\):、]", str(option))
        letters.append(match.group(1) if match else OPTION_LETTERS[idx])
    return "".join(letters) or "ABCD"


def extract_answer_text(output: str) -> str:
    matches = re.findall(r"<answer>\s*(.*?)\s*</answer>", str(output), re.DOTALL)
    return matches[-1].strip() if matches else ""


def _match_choice_from_text(
    text: str,
    options: Optional[List[str]] = None,
    *,
    allow_bare_letter: bool,
) -> str:
    letters = option_letters(options or [])
    value = str(text or "").strip()
    if not value:
        return ""

    match = re.match(
        rf"^\s*\(?([{re.escape(letters)}])\)?(?:[\.\):、]|\s|$)",
        value.upper(),
    )
    if match:
        return match.group(1)

    normalized_answer = strip_option_prefix(value).casefold()
    for idx, option in enumerate(options or []):
        if strip_option_prefix(option).casefold() == normalized_answer:
            return OPTION_LETTERS[idx]

    explicit_match = re.search(
        rf"\b(?:final\s+answer|correct\s+answer|answer|option|choice)"
        rf"\s*(?:is|:|=)?\s*\(?([{re.escape(letters)}])\)?\b",
        value,
        flags=re.IGNORECASE,
    )
    if explicit_match:
        return explicit_match.group(1).upper()

    if allow_bare_letter:
        bare_match = re.search(rf"\b([{re.escape(letters)}])\b", value.upper())
        if bare_match:
            return bare_match.group(1)
    return ""


def _match_choices_from_text(
    text: str,
    options: Optional[List[str]] = None,
    *,
    allow_bare_letter: bool,
) -> str:
    letters = option_letters(options or [])
    value = str(text or "").strip()
    if not value:
        return ""

    compact = re.sub(r"[\s,;/&+]+|(?:AND)", "", value.upper())
    if compact and all(char in letters for char in compact):
        return ",".join(sorted(set(compact)))

    tokens = re.findall(
        rf"(?<![A-Z0-9])([{re.escape(letters)}])(?![A-Z0-9])",
        value.upper(),
    )
    if tokens and allow_bare_letter:
        return ",".join(sorted(set(tokens)))

    explicit_match = re.search(
        rf"\b(?:final\s+answer|correct\s+answer|answer|option|choice)"
        rf"\s*(?:is|:|=)?\s*"
        rf"([{re.escape(letters)}](?:\s*(?:,|/|&|\+|and)\s*[{re.escape(letters)}])*)",
        value,
        flags=re.IGNORECASE,
    )
    if explicit_match:
        return _match_choices_from_text(
            explicit_match.group(1),
            options,
            allow_bare_letter=True,
        )

    single = _match_choice_from_text(value, options, allow_bare_letter=allow_bare_letter)
    if single:
        return single
    return ""


def extract_choice_letter(output: str, options: Optional[List[str]] = None) -> str:
    answer_text = extract_answer_text(output)
    if answer_text:
        return _match_choice_from_text(answer_text, options, allow_bare_letter=True)
    return _match_choice_from_text(str(output), options, allow_bare_letter=False)


def extract_choice_letters(output: str, options: Optional[List[str]] = None) -> str:
    answer_text = extract_answer_text(output)
    if answer_text:
        return _match_choices_from_text(answer_text, options, allow_bare_letter=True)
    return _match_choices_from_text(str(output), options, allow_bare_letter=False)


def locate_video_path(video_dir: Path, video_key: str, benchmark: str) -> Path:
    raw = Path(str(video_key))
    if raw.is_absolute():
        return raw

    candidates: List[Path] = []
    if raw.suffix:
        candidates.append(video_dir / raw)
    else:
        for suffix in (".mp4", ".mkv", ".webm", ".mov"):
            candidates.append(video_dir / f"{video_key}{suffix}")
        if benchmark == "dailyomni":
            candidates.append(video_dir / video_key / f"{video_key}_video.mp4")
            candidates.append(video_dir / video_key / f"{video_key}.mp4")
        candidates.append(video_dir / video_key)

    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _dataset_root_from_video_dir(video_dir: Path) -> Path:
    path = Path(video_dir)
    if path.name == "videos" and path.parent.name in {"OmniVideoBench", "LVOmniBench"}:
        return path.parent.parent
    if path.name == "data" and path.parent.name == "videomme":
        return path.parent.parent.parent
    if path.name in {"OmniVideoBench", "LVBench", "Video-MME", "VideoMME", "LVOmniBench"}:
        return path.parent
    return path


def locate_traceav_video_path(video_dir: Path, mapping_row: Dict[str, Any]) -> Path:
    root = _dataset_root_from_video_dir(video_dir)
    source = str(mapping_row.get("source") or "").casefold()
    source_id = str(mapping_row.get("id") or "").strip()
    source_path = Path(source_id)
    source_stem = source_path.stem if source_path.suffix else source_id
    filename = source_path.name if source_path.suffix else f"{source_id}.mp4"

    candidates: List[Path] = []
    if source == "omnivideobench":
        candidates.extend(
            [
                root / "OmniVideoBench" / "videos" / filename,
                root / "OmniVideoBench" / filename,
                Path(video_dir) / "videos" / filename,
                Path(video_dir) / filename,
            ]
        )
    elif source == "lvbench":
        candidates.extend(
            [
                root / "LVBench" / filename,
                root / "LVBench" / "video_chunks" / filename,
                Path(video_dir) / filename,
            ]
        )
    elif source == "videomme":
        candidates.extend(
            [
                root / "Video-MME" / "videomme" / "data" / filename,
                root / "VideoMME" / "videomme" / "data" / filename,
                root / "Video-MME" / filename,
                Path(video_dir) / filename,
            ]
        )
    else:
        candidates.extend(
            [
                Path(video_dir) / filename,
                root / filename,
                root / source / filename,
            ]
        )

    # Some local mirrors use stems without extensions in nested directories.
    for base in (
        root / "OmniVideoBench" / "videos",
        root / "LVBench",
        root / "Video-MME" / "videomme" / "data",
    ):
        candidates.append(base / f"{source_stem}.mp4")

    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def build_prompt(item: BenchmarkItem) -> str:
    options_text = "\n".join(str(option) for option in item.options)
    letters = ", ".join(option_letters(item.options))
    if item.metadata.get("media_type") == "image_audio":
        return (
            "Please answer the following question based on the given image and audio.\n\n"
            f"Question:\n{item.question}\n\n"
            f"Options:\n{options_text}\n\n"
            "Answer format requirement (STRICT):\n"
            "- Your output MUST contain ONLY tags, with NO extra text outside tags.\n"
            "- Use <think>...</think><answer>A</answer>.\n"
            f"- The final answer must be exactly one option letter from: {letters}.\n"
        )
    if item.metadata.get("media_type") == "static_video":
        return (
            "Please answer the following question based on the given video and audio. "
            "The video is a static image paired with the original audio.\n\n"
            f"Question:\n{item.question}\n\n"
            f"Options:\n{options_text}\n\n"
            "Answer format requirement (STRICT):\n"
            "- Your output MUST contain ONLY tags, with NO extra text outside tags.\n"
            "- Use <think>...</think><answer>A</answer>.\n"
            f"- The final answer must be exactly one option letter from: {letters}.\n"
        )

    is_multiple = item.metadata.get("question_type") == "multiple" or "," in item.correct_answer
    if is_multiple:
        answer_requirement = (
            "- This is a multiple-answer question: two or more options are correct.\n"
            "- Select ALL correct option letters and only the correct option letters.\n"
            "- Use either <think>...</think><answer>A,C</answer> or "
            "<think>...</think><interval>[start, end]</interval>.\n"
            f"- The final answer must contain two or more option letters from: {letters}.\n"
            "- Separate letters with commas and do not add words.\n"
            "- Do NOT output only one letter for this question.\n"
        )
    else:
        answer_requirement = (
            "- Use either <think>...</think><answer>A</answer> or "
            "<think>...</think><interval>[start, end]</interval>.\n"
            f"- The final answer must be exactly one option letter from: {letters}.\n"
        )
    return (
        "You are given a video with audio. Answer the multiple-choice question "
        "using the video and audio evidence.\n\n"
        f"Question:\n{item.question}\n\n"
        f"Options:\n{options_text}\n\n"
        "Answer format requirement (STRICT):\n"
        "- Your output MUST contain ONLY tags, with NO extra text outside tags.\n"
        f"{answer_requirement}"
    )


def _omnibench_dataset_root(input_file: Path, media_dir: Path) -> Path:
    input_file = Path(input_file)
    if input_file.is_dir() and input_file.name == "data":
        return input_file.parent
    if input_file.is_file() and input_file.parent.name == "data":
        return input_file.parent.parent
    if Path(media_dir).name == "media":
        return Path(media_dir).parent
    return input_file if input_file.is_dir() else input_file.parent


def _omnibench_input_paths(input_file: Path) -> List[Path]:
    input_file = Path(input_file)
    if input_file.is_file():
        return [input_file]
    if input_file.is_dir():
        paths = sorted(input_file.glob("*.parquet"))
        if paths:
            return paths
        paths = sorted((input_file / "data").glob("*.parquet"))
        if paths:
            return paths
        paths = sorted(input_file.glob("*.jsonl")) + sorted(input_file.glob("*.json"))
        if paths:
            return paths
    raise FileNotFoundError(
        f"No OmniBench parquet/json input found under {input_file}. "
        "Run evalkit/prepare_omnibench_hf.py first or pass --input_file."
    )


def _iter_omnibench_rows(input_file: Path):
    paths = _omnibench_input_paths(input_file)
    suffixes = {path.suffix.lower() for path in paths}
    if suffixes <= {".parquet"}:
        try:
            from datasets import Audio, Image, load_dataset
        except ImportError as exc:
            raise ImportError("OmniBench parquet loading requires datasets.") from exc
        dataset = load_dataset(
            "parquet",
            data_files=[str(path) for path in paths],
            split="train",
        )
        if "audio" in dataset.column_names:
            dataset = dataset.cast_column("audio", Audio(decode=False))
        if "image" in dataset.column_names:
            dataset = dataset.cast_column("image", Image(decode=False))
        for row in dataset:
            yield row
        return

    for path in paths:
        for row in _read_table_records(path):
            yield row


def _first_existing_path(candidates: Iterable[Path]) -> Optional[Path]:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _locate_omnibench_media_file(
    dataset_root: Path,
    raw_path: Any,
    media_kind: str,
) -> Optional[Path]:
    if not raw_path:
        return None
    raw = Path(str(raw_path))
    if raw.is_absolute() and raw.exists():
        return raw
    candidates = [
        dataset_root / raw,
        dataset_root / "mm_data" / media_kind / raw.name,
        dataset_root / "mm_data" / f"{media_kind}s" / raw.name,
        dataset_root / media_kind / raw.name,
        dataset_root / f"{media_kind}s" / raw.name,
    ]
    return _first_existing_path(candidates)


def _media_suffix(value: Any, raw_path: Any, fallback: Optional[Path], default: str) -> str:
    if fallback and fallback.suffix:
        return fallback.suffix
    if isinstance(value, dict) and value.get("path"):
        suffix = Path(str(value["path"])).suffix
        if suffix:
            return suffix
    if raw_path:
        suffix = Path(str(raw_path)).suffix
        if suffix:
            return suffix
    return default


def _write_image_file(value: Any, fallback: Optional[Path], output_path: Path) -> str:
    if fallback and fallback.exists():
        return str(fallback)
    if output_path.exists():
        return str(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(value, "save"):
        image = value.convert("RGB") if hasattr(value, "convert") else value
        image.save(output_path)
        return str(output_path)

    if isinstance(value, dict):
        path = value.get("path")
        if path and Path(path).exists():
            return str(path)
        payload = value.get("bytes")
        if payload:
            output_path.write_bytes(payload)
            return str(output_path)
        array = value.get("array")
        if array is not None:
            from PIL import Image
            import numpy as np

            Image.fromarray(np.asarray(array)).save(output_path)
            return str(output_path)

    if isinstance(value, (bytes, bytearray)):
        output_path.write_bytes(bytes(value))
        return str(output_path)
    return ""


def _write_audio_file(value: Any, fallback: Optional[Path], output_path: Path) -> str:
    if fallback and fallback.exists():
        return str(fallback)
    if output_path.exists():
        return str(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, dict):
        path = value.get("path")
        if path and Path(path).exists():
            return str(path)
        payload = value.get("bytes")
        if payload:
            output_path.write_bytes(payload)
            return str(output_path)
        array = value.get("array")
        sampling_rate = value.get("sampling_rate")
        if array is not None and sampling_rate:
            try:
                import soundfile as sf

                sf.write(output_path, array, int(sampling_rate))
            except ImportError:
                import numpy as np
                from scipy.io import wavfile

                wavfile.write(output_path, int(sampling_rate), np.asarray(array))
            return str(output_path)

    if isinstance(value, (bytes, bytearray)):
        output_path.write_bytes(bytes(value))
        return str(output_path)
    return ""


def _static_video_path(media_dir: Path, idx: int) -> Path:
    return Path(media_dir) / "static_videos" / f"sample_{idx}.mp4"


def _ensure_static_video(
    *,
    image_path: str,
    audio_path: str,
    video_path: str,
) -> str:
    output_path = Path(video_path)
    if output_path.exists() and output_path.stat().st_size > 0:
        return str(output_path)
    if not image_path or not Path(image_path).exists():
        raise FileNotFoundError(f"static video image not found: {image_path}")
    if not audio_path or not Path(audio_path).exists():
        raise FileNotFoundError(f"static video audio not found: {audio_path}")

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to build OmniBench static_video inputs")

    encoders = subprocess.run(
        [ffmpeg, "-hide_banner", "-encoders"],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ).stdout
    if "libx264" in encoders:
        video_codec_args = ["-c:v", "libx264", "-preset", "veryfast", "-tune", "stillimage"]
    elif "libopenh264" in encoders:
        video_codec_args = ["-c:v", "libopenh264", "-b:v", "900k"]
    elif re.search(r"\bmpeg4\b", encoders):
        video_codec_args = ["-c:v", "mpeg4", "-q:v", "5"]
    else:
        raise RuntimeError("ffmpeg has no usable mp4 video encoder")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f"{output_path.stem}.{os.getpid()}.tmp.mp4")
    frame_rate = "4"
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-loop",
        "1",
        "-framerate",
        frame_rate,
        "-i",
        image_path,
        "-i",
        audio_path,
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-vf",
        "scale='min(1920,iw)':'min(1920,ih)':force_original_aspect_ratio=decrease,scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p",
        *video_codec_args,
        "-r",
        frame_rate,
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(tmp_path),
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        tmp_path.replace(output_path)
    except subprocess.CalledProcessError as exc:
        if tmp_path.exists():
            tmp_path.unlink()
        stderr = exc.stderr.decode("utf-8", errors="replace") if exc.stderr else ""
        raise RuntimeError(f"ffmpeg failed for {video_path}: {stderr}") from exc
    return str(output_path)


def _materialize_omnibench_media(
    row: Dict[str, Any],
    dataset_root: Path,
    media_dir: Path,
    idx: int,
) -> Dict[str, str]:
    image_ref = (
        row.get("image_path")
        or row.get("image path")
        or row.get("image")
        if isinstance(row.get("image"), str)
        else row.get("image_path") or row.get("image path")
    )
    audio_ref = (
        row.get("audio_path")
        or row.get("audio path")
        or row.get("audio")
        if isinstance(row.get("audio"), str)
        else row.get("audio_path") or row.get("audio path")
    )
    image_fallback = _locate_omnibench_media_file(dataset_root, image_ref, "image")
    audio_fallback = _locate_omnibench_media_file(dataset_root, audio_ref, "audio")
    image_suffix = _media_suffix(row.get("image"), image_ref, image_fallback, ".jpg")
    audio_suffix = _media_suffix(row.get("audio"), audio_ref, audio_fallback, ".wav")
    image_path = _write_image_file(
        row.get("image"),
        image_fallback,
        Path(media_dir) / "images" / f"sample_{idx}{image_suffix}",
    )
    audio_path = _write_audio_file(
        row.get("audio"),
        audio_fallback,
        Path(media_dir) / "audios" / f"sample_{idx}{audio_suffix}",
    )
    return {"image_path": image_path, "audio_path": audio_path}


def flatten_omnibench(
    input_file: Path,
    video_dir: Path,
    media_mode: str = "image_audio",
) -> List[BenchmarkItem]:
    if media_mode not in {"image_audio", "static_video"}:
        raise ValueError(f"Unsupported OmniBench media mode: {media_mode}")
    media_dir = Path(video_dir)
    dataset_root = _omnibench_dataset_root(input_file, media_dir)
    items: List[BenchmarkItem] = []
    for idx, row in enumerate(_iter_omnibench_rows(input_file)):
        options = _choice_options(row.get("options"))
        correct = normalize_answer_letter(
            row.get("answer") or row.get("correct answer") or row.get("correct_answer"),
            options,
        )
        media_paths = _materialize_omnibench_media(row, dataset_root, media_dir, idx)
        sample_index = row.get("index", idx)
        metadata = {
            "question_index": idx,
            "source_index": sample_index,
            "media_type": media_mode,
            "task_type": row.get("task type") or row.get("task_type"),
            "audio_type": row.get("audio type") or row.get("audio_type"),
            "audio_content": row.get("audio content") or row.get("audio_content"),
            "image_content": row.get("image content") or row.get("image_content"),
            "image_path_source": row.get("image_path"),
            "audio_path_source": row.get("audio_path"),
            "static_image_path": media_paths["image_path"],
            "static_audio_path": media_paths["audio_path"],
        }
        video_path = ""
        image_path = media_paths["image_path"]
        audio_path = media_paths["audio_path"]
        if media_mode == "static_video":
            video_path = str(_static_video_path(media_dir, idx))
            image_path = ""
            audio_path = ""
        items.append(
            BenchmarkItem(
                sample_id=f"omnibench:{sample_index}",
                benchmark="omnibench",
                item_index=len(items),
                video_key=str(sample_index),
                video_path=video_path,
                question=str(row.get("question") or ""),
                options=options,
                correct_answer=correct,
                metadata=metadata,
                image_path=image_path,
                audio_path=audio_path,
            )
        )
    return items


def flatten_omnivideobench(input_file: Path, video_dir: Path) -> List[BenchmarkItem]:
    rows = _read_table_records(input_file)
    items: List[BenchmarkItem] = []
    for video_idx, video_row in enumerate(rows):
        video_key = str(video_row.get("video") or video_row.get("video_id") or "")
        questions = _coerce_list(
            video_row.get("questions")
            or video_row.get("Questions")
            or video_row.get("qas")
            or video_row.get("qa")
        )
        if not questions and (video_row.get("question") or video_row.get("Question")):
            questions = [video_row]
        for question_idx, qa in enumerate(questions):
            if not isinstance(qa, dict):
                continue
            options = _coerce_list(
                qa.get("options")
                or qa.get("Options")
                or qa.get("Choice")
                or qa.get("choices")
            )
            correct = normalize_answer_letter(
                qa.get("correct_option")
                or qa.get("Correct_option")
                or qa.get("correct_answer")
                or qa.get("Answer")
                or qa.get("answer"),
                options,
            )
            metadata = {
                "video_index": video_idx,
                "question_index": question_idx,
                "video_type": video_row.get("video_type"),
                "duration": video_row.get("duration"),
                "question_type": qa.get("question_type"),
                "audio_type": qa.get("audio_type"),
                "answer_text": qa.get("answer"),
            }
            sample_question_idx = question_idx
            if video_row is qa:
                sample_question_idx = int(video_row.get("question_id") or video_idx)
            sample_id = f"omnivideobench:{video_key}:q{sample_question_idx}"
            items.append(
                BenchmarkItem(
                    sample_id=sample_id,
                    benchmark="omnivideobench",
                    item_index=len(items),
                    video_key=video_key,
                    video_path=str(locate_video_path(video_dir, video_key, "omnivideobench")),
                    question=str(qa.get("question") or qa.get("Question") or ""),
                    options=options,
                    correct_answer=correct,
                    metadata=metadata,
                )
            )
    return items


def flatten_dailyomni(input_file: Path, video_dir: Path) -> List[BenchmarkItem]:
    rows = _read_table_records(input_file)
    items: List[BenchmarkItem] = []
    for idx, qa in enumerate(rows):
        video_key = str(qa.get("video_id") or qa.get("video") or "")
        options = list(qa.get("Choice") or qa.get("choices") or qa.get("options") or [])
        correct = normalize_answer_letter(qa.get("Answer") or qa.get("answer"), options)
        metadata = {
            "question_index": idx,
            "question_type": qa.get("Type") or qa.get("question_type"),
            "video_category": qa.get("video_category"),
            "content_parent_category": qa.get("content_parent_category"),
            "content_fine_category": qa.get("content_fine_category"),
            "video_duration": qa.get("video_duration"),
            "explanation": qa.get("Explaination") or qa.get("Explanation"),
        }
        sample_id = f"dailyomni:{video_key}:q{idx}"
        items.append(
            BenchmarkItem(
                sample_id=sample_id,
                benchmark="dailyomni",
                item_index=len(items),
                video_key=video_key,
                video_path=str(locate_video_path(video_dir, video_key, "dailyomni")),
                question=str(qa.get("Question") or qa.get("question") or ""),
                options=options,
                correct_answer=correct,
                metadata=metadata,
            )
        )
    return items


def flatten_lvomnibench(input_file: Path, video_dir: Path) -> List[BenchmarkItem]:
    rows = _read_table_records(input_file)
    items: List[BenchmarkItem] = []
    for idx, qa in enumerate(rows):
        video_key = str(qa.get("video_id") or qa.get("video") or "")
        options = _coerce_list(
            qa.get("options")
            or qa.get("Options")
            or qa.get("choices")
            or qa.get("Choice")
        )
        correct = normalize_answer_letter(
            qa.get("correct_option")
            or qa.get("Correct_option")
            or qa.get("correct_answer")
            or qa.get("Answer")
            or qa.get("answer"),
            options,
        )
        metadata = {
            "question_index": idx,
            "question_type": qa.get("question_type"),
            "audio_type": qa.get("audio_type"),
            "difficulty": qa.get("difficulty"),
            "video_category": qa.get("video_category"),
            "video_duration": qa.get("duration") or qa.get("video_duration"),
        }
        sample_id = f"lvomnibench:{video_key}:q{idx}"
        items.append(
            BenchmarkItem(
                sample_id=sample_id,
                benchmark="lvomnibench",
                item_index=len(items),
                video_key=video_key,
                video_path=str(locate_video_path(video_dir, video_key, "lvomnibench")),
                question=str(qa.get("question") or qa.get("Question") or ""),
                options=options,
                correct_answer=correct,
                metadata=metadata,
            )
        )
    return items


def _read_traceav_mapping(data_dir: Path) -> Dict[str, Dict[str, Any]]:
    mapping_path = data_dir / TRACEAV_MAPPING_FILE
    if not mapping_path.exists():
        raise FileNotFoundError(f"TraceAV mapping not found: {mapping_path}")
    mapping: Dict[str, Dict[str, Any]] = {}
    for row in _read_jsonl(mapping_path):
        video_id = str(row.get("video_id") or "")
        if video_id:
            mapping[video_id] = row
    return mapping


def _traceav_options(value: Any) -> List[str]:
    parsed = _json_loads_maybe(value)
    if isinstance(parsed, dict):
        options = []
        for letter in OPTION_LETTERS:
            if letter in parsed:
                options.append(f"{letter}. {parsed[letter]}")
        return options
    values = _coerce_list(parsed)
    return [str(item) for item in values]


def _traceav_input_rows(input_file: Path) -> List[Dict[str, Any]]:
    input_file = Path(input_file)
    if input_file.is_dir():
        rows: List[Dict[str, Any]] = []
        for path in sorted(input_file.glob("*.jsonl")):
            if (
                path.name == TRACEAV_MAPPING_FILE
                or path.name.startswith("resolved_")
                or path.name.startswith("traceavbench_resolved")
            ):
                continue
            rows.extend(_read_jsonl(path))
        return rows
    return _read_table_records(input_file)


def flatten_traceavbench(input_file: Path, video_dir: Path) -> List[BenchmarkItem]:
    input_file = Path(input_file)
    data_dir = input_file if input_file.is_dir() else input_file.parent
    rows = _traceav_input_rows(input_file)
    mapping = _read_traceav_mapping(data_dir)
    items: List[BenchmarkItem] = []
    for idx, qa in enumerate(rows):
        video_id = str(qa.get("video_id") or "")
        mapping_row = mapping.get(video_id, {"video_id": video_id, "source": "", "id": video_id})
        options = _traceav_options(qa.get("options"))
        correct = normalize_answer_letters(qa.get("correct_options"), options)
        metadata = {
            "question_index": idx,
            "question_id": qa.get("question_id"),
            "task_type": qa.get("task_type"),
            "source": mapping_row.get("source"),
            "source_id": mapping_row.get("id"),
            "question_type": qa.get("question_type"),
            "minute_hop_count": qa.get("minute_hop_count"),
            "hop_length_label": qa.get("hop_length_label"),
            "difficulty": qa.get("difficulty"),
            "answer_text": qa.get("answer_text"),
            "trajectory_with_timestamps": _json_loads_maybe(
                qa.get("trajectory_with_timestamps")
            ),
        }
        sample_id = (
            f"traceavbench:{qa.get('task_type')}:{video_id}:q{qa.get('question_id', idx)}"
        )
        items.append(
            BenchmarkItem(
                sample_id=sample_id,
                benchmark="traceavbench",
                item_index=len(items),
                video_key=video_id,
                video_path=str(locate_traceav_video_path(video_dir, mapping_row)),
                question=str(qa.get("question") or ""),
                options=options,
                correct_answer=correct,
                metadata=metadata,
            )
        )
    return items


def load_benchmark_items(
    benchmark: str,
    input_file: Path,
    video_dir: Path,
    omnibench_media_mode: str = "image_audio",
) -> List[BenchmarkItem]:
    if benchmark == "omnibench":
        return flatten_omnibench(input_file, video_dir, omnibench_media_mode)
    if benchmark == "omnivideobench":
        return flatten_omnivideobench(input_file, video_dir)
    if benchmark == "dailyomni":
        return flatten_dailyomni(input_file, video_dir)
    if benchmark == "lvomnibench":
        return flatten_lvomnibench(input_file, video_dir)
    if benchmark == "traceavbench":
        return flatten_traceavbench(input_file, video_dir)
    raise ValueError(f"Unsupported benchmark: {benchmark}")


def _call_with_retry(
    inferencer: Any,
    item: BenchmarkItem,
    prompt: str,
    generation_kwargs: Dict[str, Any],
    max_retries: int,
) -> Any:
    last_error: Optional[Exception] = None
    for attempt in range(int(max_retries) + 1):
        try:
            if item.metadata.get("media_type") == "static_video":
                _ensure_static_video(
                    image_path=str(item.metadata.get("static_image_path") or ""),
                    audio_path=str(item.metadata.get("static_audio_path") or ""),
                    video_path=item.video_path,
                )
            if item.image_path or item.audio_path:
                if not hasattr(inferencer, "generate_image_audio_result"):
                    raise AttributeError(
                        "inferencer does not support image/audio inputs"
                    )
                return inferencer.generate_image_audio_result(
                    image_path=item.image_path or None,
                    audio_path=item.audio_path or None,
                    prompt=prompt,
                    generation_kwargs=generation_kwargs,
                )
            if hasattr(inferencer, "generate_result"):
                return inferencer.generate_result(
                    video_path=item.video_path,
                    prompt=prompt,
                    generation_kwargs=generation_kwargs,
                )
            return inferencer.generate(
                video_path=item.video_path,
                prompt=prompt,
                generation_kwargs=generation_kwargs,
            )
        except Exception as exc:
            last_error = exc
            if attempt >= int(max_retries):
                break
            time.sleep(min(2.0**attempt, 8.0))
    raise RuntimeError(f"inference failed after {int(max_retries) + 1} attempts") from last_error


def judge_output(output: Any, item: BenchmarkItem) -> Dict[str, Any]:
    if hasattr(output, "final_output"):
        raw_output = str(output.final_output)
        stage1_output = str(getattr(output, "stage1_output", "") or "")
        stage2_raw = getattr(output, "stage2_output", None)
        stage2_output = None if stage2_raw is None else str(stage2_raw)
        metadata = dict(getattr(output, "metadata", {}) or {})
        requested_zoom = bool(getattr(output, "requested_zoom", False))
        interval = getattr(output, "interval", None)
        stage2_mode = str(getattr(output, "stage2_mode", "none"))
    else:
        raw_output = str(output)
        stage1_output = raw_output
        stage2_output = None
        metadata = {}
        requested_zoom = "<interval>" in raw_output
        interval = None
        stage2_mode = "unknown"

    pred = extract_choice_letters(raw_output, item.options)
    return {
        "pred_answer": pred,
        "correct_answer": item.correct_answer,
        "correct": bool(pred and pred == item.correct_answer),
        "has_answer": bool(pred),
        "requested_zoom": requested_zoom,
        "interval": interval,
        "stage2_mode": stage2_mode,
        "stage1_output": stage1_output,
        "stage2_output": stage2_output,
        "raw_output": raw_output,
        "infer_metadata": metadata,
    }


def make_error_record(item: BenchmarkItem, error: str, prompt: str) -> Dict[str, Any]:
    payload = asdict(item)
    payload.update(
        {
            "prompt": prompt,
            "video_exists": Path(item.video_path).exists(),
            "image_exists": Path(item.image_path).exists() if item.image_path else False,
            "audio_exists": Path(item.audio_path).exists() if item.audio_path else False,
            "pred_answer": "",
            "correct": False,
            "has_answer": False,
            "error": error,
        }
    )
    return payload


def summarize_predictions(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    def bucket(field: str) -> Dict[str, Dict[str, Any]]:
        stats: Dict[str, Dict[str, Any]] = {}
        for record in records:
            metadata = record.get("metadata") or {}
            key = metadata.get(field) or record.get(field) or "unknown"
            key = str(key)
            stats.setdefault(key, {"total": 0, "correct": 0, "failed": 0})
            stats[key]["total"] += 1
            stats[key]["correct"] += int(bool(record.get("correct")))
            stats[key]["failed"] += int(bool(record.get("error")))
        for value in stats.values():
            denom = max(int(value["total"]) - int(value["failed"]), 1)
            value["accuracy"] = float(value["correct"] / denom)
        return stats

    total = len(records)
    failed = sum(1 for record in records if record.get("error"))
    correct = sum(1 for record in records if record.get("correct"))
    answered = sum(1 for record in records if record.get("has_answer"))
    valid_total = max(total - failed, 0)
    return {
        "total": total,
        "valid_total": valid_total,
        "failed": failed,
        "answered": answered,
        "correct": correct,
        "accuracy": float(correct / max(total, 1)),
        "valid_accuracy": float(correct / max(valid_total, 1)),
        "by_question_type": bucket("question_type"),
        "by_task_type": bucket("task_type"),
        "by_audio_type": bucket("audio_type"),
        "by_video_type": bucket("video_type"),
        "by_video_category": bucket("video_category"),
        "by_content_parent_category": bucket("content_parent_category"),
        "by_video_duration": bucket("video_duration"),
        "by_difficulty": bucket("difficulty"),
    }


def merge_shard_outputs(output_dir: Path) -> Dict[str, Any]:
    output_dir = Path(output_dir)
    shard_dirs = sorted(
        path
        for path in output_dir.glob("shard_*")
        if path.is_dir() and (path / "predictions.jsonl").exists()
    )
    records: List[Dict[str, Any]] = []
    for shard_dir in shard_dirs:
        records.extend(_read_jsonl(shard_dir / "predictions.jsonl"))

    records.sort(key=lambda record: int(record.get("item_index", 10**12)))
    merged_path = output_dir / "predictions.jsonl"
    if merged_path.exists():
        merged_path.unlink()
    for record in records:
        _append_jsonl(merged_path, record)

    report = {
        "output_path": str(merged_path),
        "shard_count": len(shard_dirs),
        "shards": [str(path) for path in shard_dirs],
        **summarize_predictions(records),
    }
    _write_json(output_dir / "report.json", report)
    return report


def evaluate_items(
    *,
    items: List[BenchmarkItem],
    inferencer: Any,
    output_path: Path,
    report_path: Path,
    checkpoint_path: Path,
    generation_kwargs: Optional[Dict[str, Any]] = None,
    max_items: Optional[int] = None,
    max_retries: int = 2,
    num_shards: int = 1,
    shard_index: int = 0,
    overwrite: bool = False,
    allow_missing_video: bool = False,
) -> Dict[str, Any]:
    output_path = Path(output_path)
    report_path = Path(report_path)
    checkpoint_path = Path(checkpoint_path)
    num_shards = int(num_shards)
    shard_index = int(shard_index)
    if num_shards < 1:
        raise ValueError("num_shards must be >= 1")
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError("shard_index must satisfy 0 <= shard_index < num_shards")
    if overwrite:
        _reset_outputs([output_path, report_path, checkpoint_path])

    checkpoint = _load_checkpoint(checkpoint_path)
    start_index = int(checkpoint.get("next_index", 0))
    records = _read_jsonl(output_path)
    generation_kwargs = dict(generation_kwargs or {})
    processed_this_run = 0
    next_index = start_index

    for idx, item in enumerate(items):
        if idx < start_index:
            continue
        if idx % num_shards != shard_index:
            continue
        if max_items is not None and processed_this_run >= int(max_items):
            break

        prompt = build_prompt(item)
        try:
            if item.metadata.get("media_type") == "static_video":
                _ensure_static_video(
                    image_path=str(item.metadata.get("static_image_path") or ""),
                    audio_path=str(item.metadata.get("static_audio_path") or ""),
                    video_path=item.video_path,
                )
            if not allow_missing_video:
                if item.image_path or item.audio_path:
                    missing = [
                        path
                        for path in (item.image_path, item.audio_path)
                        if path and not Path(path).exists()
                    ]
                    if missing:
                        raise FileNotFoundError(
                            f"media not found: {', '.join(missing)}"
                        )
                elif not Path(item.video_path).exists():
                    raise FileNotFoundError(f"video not found: {item.video_path}")
            output = _call_with_retry(
                inferencer=inferencer,
                item=item,
                prompt=prompt,
                generation_kwargs=generation_kwargs,
                max_retries=max_retries,
            )
            record = asdict(item)
            record.update(judge_output(output, item))
            record["prompt"] = prompt
            record["video_exists"] = Path(item.video_path).exists()
            record["image_exists"] = (
                Path(item.image_path).exists() if item.image_path else False
            )
            record["audio_exists"] = (
                Path(item.audio_path).exists() if item.audio_path else False
            )
            record["error"] = None
        except Exception as exc:
            record = make_error_record(item, repr(exc), prompt)

        _append_jsonl(output_path, record)
        records.append(record)
        processed_this_run += 1
        next_index = idx + 1
        report = {
            "output_path": str(output_path),
            "processed_this_run": processed_this_run,
            "num_shards": num_shards,
            "shard_index": shard_index,
            "next_index": next_index,
            **summarize_predictions(records),
        }
        _write_json(report_path, report)
        _write_json(checkpoint_path, report)

    final_report = {
        "output_path": str(output_path),
        "processed_this_run": processed_this_run,
        "num_shards": num_shards,
        "shard_index": shard_index,
        "next_index": next_index,
        **summarize_predictions(records),
    }
    _write_json(report_path, final_report)
    _write_json(checkpoint_path, final_report)
    return final_report


def build_inferencer(model_path: str, args: argparse.Namespace) -> Any:
    from omnireasoner_infer import OmniReasonerInfer

    return OmniReasonerInfer.from_pretrained(
        pretrained=model_path,
        device=args.device,
        device_map=args.device_map,
        attn_implementation=args.attn_implementation,
        use_two_stage=not args.disable_two_stage,
        fast_fps=args.fast_fps,
        fast_max_frames=args.fast_max_frames,
        fast_max_pixels=args.fast_max_pixels,
        slow_fps=args.slow_fps,
        slow_max_frames=args.slow_max_frames,
        slow_max_pixels=args.slow_max_pixels,
        max_new_tokens=args.max_new_tokens,
        use_audio_in_video=not args.no_audio_in_video,
        enable_timeanchor_patch=not args.disable_timeanchor_patch,
        insert_time_anchors=not args.disable_time_anchors,
        drop_tool_return_media=args.drop_tool_return_media,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate OmniReasonerInfer on OmniBench, OmniVideoBench, Daily-Omni, "
            "LVOmniBench, or TraceAV-Bench."
        )
    )
    parser.add_argument("--benchmark", choices=sorted(BENCHMARK_DEFAULTS), required=True)
    parser.add_argument("--input_file", type=Path, default=None)
    parser.add_argument("--video_dir", type=Path, default=None)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument(
        "--omnibench_media_mode",
        choices=("image_audio", "static_video"),
        default="image_audio",
        help="OmniBench input adaptation. image_audio is the official setting.",
    )
    parser.add_argument("--max_items", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=10240)
    parser.add_argument("--max_retries", type=int, default=2)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--shard_index", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--device_map", default="auto")
    parser.add_argument("--attn_implementation", default="flash_attention_2")
    parser.add_argument("--disable_two_stage", action="store_true")
    parser.add_argument("--disable_timeanchor_patch", action="store_true")
    parser.add_argument(
        "--disable_time_anchors",
        action="store_true",
        help=(
            "Keep OmniReasoner processor/RoPE compatibility patches for two-stage "
            "full-video + zoom-clip inference, but do not insert textual TimeAnchor "
            "markers into video placeholders."
        ),
    )
    parser.add_argument("--fast_fps", type=float, default=1)
    parser.add_argument("--fast_max_frames", type=int, default=512)
    parser.add_argument("--fast_max_pixels", type=int, default=50176)
    parser.add_argument("--slow_fps", type=float, default=2)
    parser.add_argument("--slow_max_frames", type=int, default=60)
    parser.add_argument("--slow_max_pixels", type=int, default=100352)
    parser.add_argument("--no_audio_in_video", action="store_true")
    parser.add_argument(
        "--drop_tool_return_media",
        action="store_true",
        default=str(os.environ.get("DROP_TOOL_RETURN_MEDIA", "")).lower()
        in {"1", "true", "yes", "y", "on"},
        help=(
            "Ablation: keep the stage-2/tool turn, but remove the audio/video "
            "payload returned by the zoom tool. Can also be enabled with "
            "DROP_TOOL_RETURN_MEDIA=1."
        ),
    )
    parser.add_argument("--allow_missing_video", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--question_type_filter",
        choices=("single", "multiple"),
        default=None,
        help="Evaluate only items whose metadata.question_type matches this value.",
    )
    parser.add_argument(
        "--merge_shards",
        action="store_true",
        help="Merge output_dir/shard_*/predictions.jsonl and write top-level report.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.merge_shards:
        report = merge_shard_outputs(args.output_dir)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    defaults = BENCHMARK_DEFAULTS[args.benchmark]
    input_file = args.input_file or defaults["input_file"]
    video_dir = args.video_dir or defaults["video_dir"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_lock = _acquire_output_lock(args.output_dir)

    items = load_benchmark_items(
        args.benchmark,
        input_file,
        video_dir,
        omnibench_media_mode=args.omnibench_media_mode,
    )
    if args.question_type_filter:
        items = [
            item
            for item in items
            if str(item.metadata.get("question_type") or "").lower()
            == args.question_type_filter
        ]
    inferencer = build_inferencer(args.model_path, args)
    generation_kwargs = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_new_tokens": args.max_new_tokens,
    }
    report = evaluate_items(
        items=items,
        inferencer=inferencer,
        output_path=args.output_dir / "predictions.jsonl",
        report_path=args.output_dir / "report.json",
        checkpoint_path=args.output_dir / "checkpoint.json",
        generation_kwargs=generation_kwargs,
        max_items=args.max_items,
        max_retries=args.max_retries,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
        overwrite=args.overwrite,
        allow_missing_video=args.allow_missing_video,
    )
    output_lock.close()
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
