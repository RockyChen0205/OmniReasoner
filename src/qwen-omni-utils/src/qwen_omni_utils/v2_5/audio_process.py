import base64
import os
import shutil
import subprocess
import sys
from io import BytesIO

import audioread
import av
import librosa
import numpy as np


SAMPLE_RATE=16000


def _env_flag(name: str, default: str = "0") -> bool:
    value = str(os.getenv(name, default)).strip().lower()
    return value in {"1", "true", "yes", "y", "on"}


def _audio_decode_timeout_s() -> float:
    try:
        return float(os.getenv("OMNI_AUDIO_DECODE_TIMEOUT_S", "300"))
    except Exception:
        return 300.0


# Local merge note: local files can use ffmpeg subprocess decoding with a
# timeout; remote and in-memory inputs still fall back to upstream librosa.
def _resolve_ffmpeg_binary():
    configured = os.getenv("FFMPEG_BINARY", "ffmpeg")
    ffmpeg_bin = shutil.which(configured)
    if ffmpeg_bin is not None:
        return ffmpeg_bin

    # When Python is invoked via an absolute conda-env interpreter without
    # activating the shell, PATH may not include that env's bin directory.
    env_bin = os.path.dirname(sys.executable)
    for candidate in (
        os.path.join(env_bin, configured),
        os.path.join(env_bin, "ffmpeg"),
    ):
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def _load_audio_with_ffmpeg(path: str, audio_start: float, audio_end):
    ffmpeg_bin = _resolve_ffmpeg_binary()
    if ffmpeg_bin is None:
        raise RuntimeError("ffmpeg binary not found")

    start = max(0.0, float(audio_start or 0.0))
    duration = None
    if audio_end is not None:
        duration = max(0.0, float(audio_end) - start)

    cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
    ]
    if start > 0:
        cmd.extend(["-ss", f"{start:.6f}"])
    cmd.extend(["-i", path])
    if duration is not None:
        cmd.extend(["-t", f"{duration:.6f}"])
    cmd.extend([
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-f",
        "f32le",
        "pipe:1",
    ])

    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=_audio_decode_timeout_s(),
    )
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg audio decode failed: {stderr}")

    audio = np.frombuffer(proc.stdout, dtype=np.float32)
    if audio.size == 0:
        raise RuntimeError("ffmpeg audio decode returned empty audio")
    return audio


def _load_audio(data, audio_start: float, audio_end):
    if (
        _env_flag("OMNI_AUDIO_FAST_FFMPEG", "1")
        and isinstance(data, str)
        and not data.startswith(("http://", "https://"))
    ):
        return _load_audio_with_ffmpeg(data, audio_start, audio_end)
    return librosa.load(
        data,
        sr=SAMPLE_RATE,
        offset=audio_start,
        duration=(audio_end - audio_start) if audio_end is not None else None,
    )[0]


def _check_if_video_has_audio(video_path):
    # Local merge note: keep audio-track probing optional because probing every
    # video is expensive in large RL dataloader runs.
    if not _env_flag("OMNI_AUDIO_CHECK_AUDIO_TRACK", "0"):
        return True
    container = av.open(video_path)
    try:
        audio_streams = [stream for stream in container.streams if stream.type == "audio"]
        return bool(audio_streams)
    finally:
        container.close()


def process_audio_info(conversations: list[dict] | list[list[dict]], use_audio_in_video: bool):
    """
    Read and process audio info

    Support dict keys:

    type = audio
    - audio
    - audio_start
    - audio_end

    type = video
    - video
    - video_start
    - video_end
    """
    audios = []
    if isinstance(conversations[0], dict):
        conversations = [conversations]
    for conversation in conversations:
        for message in conversation:
            if not isinstance(message["content"], list):
                continue
            for ele in message["content"]:
                if ele["type"] == "audio":
                    if "audio" in ele or "audio_url" in ele:
                        path = ele.get("audio", ele.get("audio_url"))
                        audio_start = ele.get("audio_start", 0.0)
                        audio_end = ele.get("audio_end", None)
                        if isinstance(path, np.ndarray):
                            if path.ndim > 1:
                                raise ValueError("Support only mono audio")
                            audios.append(
                                path[int(SAMPLE_RATE * audio_start) : None if audio_end is None else int(SAMPLE_RATE * audio_end)]
                            )
                            continue
                        elif path.startswith("data:audio"):
                            _, base64_data = path.split("base64,", 1)
                            data = BytesIO(base64.b64decode(base64_data))
                        elif path.startswith("http://") or path.startswith("https://"):
                            data = audioread.ffdec.FFmpegAudioFile(path)
                        elif path.startswith("file://"):
                            data = path[len("file://") :]
                        else:
                            data = path
                    else:
                        raise ValueError("Unknown audio {}".format(ele))
                elif use_audio_in_video and ele["type"] == "video":
                    if "video" in ele or "video_url" in ele:
                        path = ele.get("video", ele.get("video_url"))
                        # Local merge note: predecoded tensor videos have no
                        # source file to extract audio from.
                        if not isinstance(path, str):
                            continue
                        audio_start = ele.get("video_start", 0.0)
                        audio_end = ele.get("video_end", None)
                        assert _check_if_video_has_audio(
                            path
                        ), "Video must has audio track when use_audio_in_video=True"
                        if path.startswith("http://") or path.startswith("https://"):
                            data = audioread.ffdec.FFmpegAudioFile(path)
                        elif path.startswith("file://"):
                            data = path[len("file://") :]
                        else:
                            data = path
                    else:
                        raise ValueError("Unknown video {}".format(ele))
                else:
                    continue
                audios.append(_load_audio(data, audio_start, audio_end))
    if len(audios) == 0:
        audios = None
    return audios
