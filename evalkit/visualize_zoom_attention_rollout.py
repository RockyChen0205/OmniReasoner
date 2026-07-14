#!/usr/bin/env python3
"""
Visualize stage-2 zoom-clip attention rollout for OmniReasoner examples.

This script is intentionally case-study oriented. It reads existing evalkit
predictions, rebuilds the stage-2 prompt with the recorded stage-1 interval and
stage-2 answer, then teacher-forces the recorded stage-2 output. Prefix KV cache
is built with flash attention; only generated tokens are decoded with eager
attention so we can collect one attention row at a time.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import textwrap
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import BatchFeature


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_R1 = REPO_ROOT / "src" / "r1-v" / "src"
if str(SRC_R1) not in sys.path:
    sys.path.insert(0, str(SRC_R1))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


ChunkKey = Tuple[str, int]


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def load_cases(path: Path, sample_ids: Optional[Sequence[str]], max_cases: int) -> List[Dict[str, Any]]:
    records = list(read_jsonl(path))
    if sample_ids:
        by_id = {str(r.get("sample_id")): r for r in records}
        out = []
        for sample_id in sample_ids:
            if sample_id not in by_id:
                raise KeyError(f"sample_id not found in {path}: {sample_id}")
            out.append(by_id[sample_id])
        return out

    out = []
    for r in records:
        if not r.get("correct"):
            continue
        if not r.get("requested_zoom"):
            continue
        if not r.get("stage2_output"):
            continue
        interval = r.get("interval")
        if not isinstance(interval, (list, tuple)) or len(interval) < 2:
            continue
        out.append(r)
        if len(out) >= max_cases:
            break
    return out


def sanitize_filename(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    return value.strip("_")[:160] or "sample"


def extract_answer(text: str) -> str:
    matches = re.findall(r"<answer>\s*(.*?)\s*</answer>", str(text or ""), re.DOTALL)
    return matches[-1].strip() if matches else ""


def get_chunked_index(token_indices: np.ndarray, tokens_per_chunk: int) -> List[Tuple[int, int]]:
    if len(token_indices) == 0:
        return []
    chunks: List[Tuple[int, int]] = []
    i = 0
    start_idx = 0
    current_chunk = 1
    while i < len(token_indices):
        if token_indices[i] >= current_chunk * tokens_per_chunk:
            chunks.append((start_idx, i))
            start_idx = i
            current_chunk += 1
        i += 1
    chunks.append((start_idx, len(token_indices)))
    return chunks


def as_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, torch.Tensor):
        if value.ndim == 0:
            return [value]
        return [x for x in value]
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def audio_token_lengths_from_inputs(inputs: BatchFeature) -> List[int]:
    feature_attention_mask = inputs.get("feature_attention_mask")
    if feature_attention_mask is None:
        return []
    lengths = feature_attention_mask.detach().cpu().sum(-1)
    input_lengths = (lengths - 1) // 2 + 1
    token_lengths = ((input_lengths - 2) // 2 + 1).clamp(min=0)
    return [int(x.item()) for x in token_lengths]


def find_video_blocks(
    ids: Sequence[int],
    vision_bos_id: int,
    vision_eos_id: int,
    video_id: int,
) -> List[Tuple[int, int]]:
    blocks: List[Tuple[int, int]] = []
    start = 0
    while True:
        try:
            bos = ids.index(vision_bos_id, start)
        except ValueError:
            break
        try:
            eos = ids.index(vision_eos_id, bos + 1)
        except ValueError:
            break
        if video_id in ids[bos : eos + 1]:
            blocks.append((bos, eos))
        start = eos + 1
    return blocks


def build_media_chunk_map(
    processor: Any,
    inputs: BatchFeature,
    full_duration: float,
    zoom_interval: Sequence[float],
    seconds_per_chunk: float,
) -> Tuple[Dict[int, ChunkKey], Dict[ChunkKey, int], Dict[ChunkKey, float], int]:
    ids = [int(x) for x in inputs["input_ids"][0].detach().cpu().tolist()]
    tokenizer = processor.tokenizer
    video_id = tokenizer.convert_tokens_to_ids(processor.video_token)
    audio_id = tokenizer.convert_tokens_to_ids(processor.audio_token)
    vision_bos_id = tokenizer.convert_tokens_to_ids(processor.vision_bos_token)
    vision_eos_id = tokenizer.convert_tokens_to_ids(processor.vision_eos_token)

    blocks = find_video_blocks(ids, vision_bos_id, vision_eos_id, video_id)
    video_grid_thw = [torch.as_tensor(x).detach().cpu() for x in as_list(inputs.get("video_grid_thw"))]
    video_second_per_grid = [
        float(x.item()) if isinstance(x, torch.Tensor) else float(x)
        for x in as_list(inputs.get("video_second_per_grid"))
    ]
    audio_lengths = audio_token_lengths_from_inputs(inputs)

    merge_size = int(getattr(processor.video_processor, "merge_size", 2))
    position_id_per_seconds = int(getattr(processor.video_processor, "position_id_per_seconds", 25))
    tokens_per_chunk = max(1, int(position_id_per_seconds * seconds_per_chunk))

    media_to_chunk: Dict[int, ChunkKey] = {}
    token_counts: Dict[ChunkKey, int] = defaultdict(int)
    chunk_abs_start: Dict[ChunkKey, float] = {}

    for video_idx, (block_start, block_end) in enumerate(blocks):
        if video_idx >= len(video_grid_thw):
            break
        segment = "full" if video_idx == 0 else "zoom" if video_idx == 1 else f"video{video_idx}"
        offset = 0.0 if segment == "full" else float(zoom_interval[0])
        grid = video_grid_thw[video_idx]
        second_per_grid = video_second_per_grid[video_idx] if video_idx < len(video_second_per_grid) else 1.0
        audio_len = audio_lengths[video_idx] if video_idx < len(audio_lengths) else 0

        block_positions = list(range(block_start, block_end + 1))
        video_positions = [p for p in block_positions if ids[p] == video_id]
        audio_positions = [p for p in block_positions if ids[p] == audio_id]

        t, h, w = [int(x.item()) for x in grid[:3]]
        h_merged = max(1, h // merge_size)
        w_merged = max(1, w // merge_size)
        video_token_indices = np.arange(t).reshape(-1, 1, 1)
        video_token_indices = np.broadcast_to(video_token_indices, (t, h_merged, w_merged)).reshape(-1)
        video_token_indices = video_token_indices * second_per_grid * position_id_per_seconds
        video_chunks = get_chunked_index(video_token_indices, tokens_per_chunk)
        audio_chunks = get_chunked_index(np.arange(audio_len), tokens_per_chunk)

        for chunk_idx, (start, end) in enumerate(video_chunks):
            key = (segment, chunk_idx)
            chunk_abs_start[key] = offset + chunk_idx * seconds_per_chunk
            for pos in video_positions[start:end]:
                media_to_chunk[pos] = key
                token_counts[key] += 1

        for chunk_idx, (start, end) in enumerate(audio_chunks):
            key = (segment, chunk_idx)
            chunk_abs_start[key] = offset + chunk_idx * seconds_per_chunk
            for pos in audio_positions[start:end]:
                media_to_chunk[pos] = key
                token_counts[key] += 1

    return media_to_chunk, dict(token_counts), chunk_abs_start, len(blocks)


def set_attention_impl(model: torch.nn.Module, implementation: str) -> None:
    for module in model.modules():
        cfg = getattr(module, "config", None)
        if cfg is not None and hasattr(cfg, "_attn_implementation"):
            cfg._attn_implementation = implementation
    cfg = getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "_attn_implementation"):
        cfg._attn_implementation = implementation
    for attr in ("text_config", "thinker_config"):
        sub = getattr(cfg, attr, None) if cfg is not None else None
        if sub is not None and hasattr(sub, "_attn_implementation"):
            sub._attn_implementation = implementation


def move_batch(inputs: BatchFeature, device: torch.device, dtype: torch.dtype) -> BatchFeature:
    moved = BatchFeature(data=dict(inputs), tensor_type=None)
    for key, value in list(moved.items()):
        if isinstance(value, torch.Tensor):
            value = value.to(device)
            if torch.is_floating_point(value):
                value = value.to(dtype)
            moved[key] = value
    return moved


def average_attention_row(attentions: Any, layer_window: int) -> np.ndarray:
    if not attentions:
        raise RuntimeError("No attentions returned. Ensure attention implementation was switched to eager.")
    n_layers = len(attentions)
    start = max(0, n_layers - int(layer_window)) if layer_window > 0 else 0
    rows = []
    for layer_idx in range(start, n_layers):
        attn = attentions[layer_idx]
        if attn is None:
            continue
        # Expected shape: [batch, heads, q_len, key_len].
        row = attn[0, :, -1, :].float().mean(dim=0)
        rows.append(row)
    if not rows:
        raise RuntimeError("Attention tensors were empty after layer filtering.")
    return torch.stack(rows, dim=0).mean(dim=0).detach().cpu().numpy()


def token_content_spans(text: str) -> List[Tuple[int, int]]:
    spans: List[Tuple[int, int]] = []
    for tag in ("think", "answer"):
        for match in re.finditer(rf"<{tag}>\s*(.*?)\s*</{tag}>", text, flags=re.DOTALL):
            spans.append((match.start(1), match.end(1)))
    if not spans:
        spans.append((0, len(text)))
    return spans


def selected_output_token_indices(tokenizer: Any, text: str, max_tokens: int) -> Tuple[List[int], List[int]]:
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    token_ids = list(encoded["input_ids"])
    if max_tokens > 0:
        token_ids = token_ids[:max_tokens]
    offsets = list(encoded.get("offset_mapping") or [])[: len(token_ids)]
    spans = token_content_spans(text)
    selected: List[int] = []
    if offsets:
        for idx, (start, end) in enumerate(offsets):
            if end <= start:
                continue
            center = (start + end) / 2.0
            if any(a <= center <= b for a, b in spans):
                selected.append(idx)
    else:
        selected = list(range(len(token_ids)))
    return token_ids, selected


def row_to_chunk_scores(row: np.ndarray, media_to_chunk: Dict[int, ChunkKey]) -> Dict[ChunkKey, float]:
    scores: Dict[ChunkKey, float] = defaultdict(float)
    max_len = len(row)
    for pos, key in media_to_chunk.items():
        if pos < max_len:
            scores[key] += float(row[pos])
    return dict(scores)


def add_scaled_scores(dst: Dict[ChunkKey, float], src: Dict[ChunkKey, float], scale: float) -> None:
    if scale == 0.0:
        return
    for key, value in src.items():
        dst[key] += scale * value


def normalize_chunk_scores(
    scores: Dict[ChunkKey, float],
    token_counts: Dict[ChunkKey, int],
    selected_count: int,
    per_token: bool,
) -> Dict[ChunkKey, float]:
    denom = max(1, int(selected_count))
    out: Dict[ChunkKey, float] = {}
    for key, value in scores.items():
        value = value / denom
        if per_token:
            value = value / max(1, int(token_counts.get(key, 1)))
        out[key] = float(value)
    return out


def scores_to_arrays(
    scores: Dict[ChunkKey, float],
    duration: float,
    zoom_interval: Sequence[float],
    seconds_per_chunk: float,
) -> Dict[str, np.ndarray]:
    n_bins = max(1, int(math.ceil(float(duration) / seconds_per_chunk)))
    arrays = {
        "full": np.zeros(n_bins, dtype=np.float32),
        "zoom": np.zeros(n_bins, dtype=np.float32),
    }
    for (segment, chunk_idx), value in scores.items():
        if segment == "full":
            abs_time = chunk_idx * seconds_per_chunk
        elif segment == "zoom":
            abs_time = float(zoom_interval[0]) + chunk_idx * seconds_per_chunk
        else:
            continue
        bin_idx = int(abs_time // seconds_per_chunk)
        if 0 <= bin_idx < n_bins:
            arrays[segment][bin_idx] += float(value)
    return arrays


def display_normalize(arrays: Sequence[np.ndarray]) -> List[np.ndarray]:
    max_value = 0.0
    for arr in arrays:
        if arr.size:
            max_value = max(max_value, float(np.nanpercentile(arr, 99)))
    max_value = max(max_value, 1e-12)
    out = []
    for arr in arrays:
        norm = np.clip(arr / max_value, 0.0, 1.0)
        out.append(np.sqrt(norm))
    return out


def extract_zoom_frames(video_path: str, interval: Sequence[float], count: int, width: int = 180) -> Image.Image:
    from decord import VideoReader, cpu as decord_cpu

    vr = VideoReader(video_path, ctx=decord_cpu(0))
    fps = float(vr.get_avg_fps())
    n_frames = int(len(vr))
    start, end = float(interval[0]), float(interval[1])
    times = np.linspace(start, end, count)
    frames: List[Image.Image] = []
    for t in times:
        idx = int(round(t * fps))
        idx = max(0, min(n_frames - 1, idx))
        arr = vr[idx].asnumpy()
        image = Image.fromarray(arr).convert("RGB")
        h = max(1, int(image.height * width / image.width))
        image = image.resize((width, h), Image.Resampling.BICUBIC)
        label_h = 24
        canvas = Image.new("RGB", (width, h + label_h), "white")
        canvas.paste(image, (0, 0))
        draw = ImageDraw.Draw(canvas)
        draw.text((6, h + 4), f"{t:.1f}s", fill=(20, 20, 20))
        frames.append(canvas)

    gap = 8
    total_w = sum(f.width for f in frames) + gap * (len(frames) - 1)
    total_h = max(f.height for f in frames)
    montage = Image.new("RGB", (total_w, total_h), "white")
    x = 0
    for frame in frames:
        montage.paste(frame, (x, 0))
        x += frame.width + gap
    return montage


def plot_case(
    record: Dict[str, Any],
    direct_arrays: Dict[str, np.ndarray],
    rollout_arrays: Dict[str, np.ndarray],
    output_path: Path,
    query_token_count: int,
    layer_window: int,
    frame_count: int,
) -> None:
    import matplotlib.pyplot as plt

    duration = float(record.get("infer_metadata", {}).get("duration") or 0.0)
    if duration <= 0:
        duration = float(record.get("metadata", {}).get("duration") or 0.0) or 1.0
    interval = record["interval"]
    answer = extract_answer(record.get("stage2_output") or record.get("raw_output") or "")
    question = str(record.get("question") or "")
    options = record.get("options") or []

    d_full, d_zoom, r_full, r_zoom = display_normalize(
        [direct_arrays["full"], direct_arrays["zoom"], rollout_arrays["full"], rollout_arrays["zoom"]]
    )

    fig = plt.figure(figsize=(13.5, 8.7), constrained_layout=False)
    gs = fig.add_gridspec(5, 1, height_ratios=[1.15, 0.72, 0.86, 1.65, 0.95], hspace=0.66)

    ax_title = fig.add_subplot(gs[0])
    ax_title.axis("off")
    title = f"Question: {question}"
    ax_title.text(0.0, 0.95, "\n".join(textwrap.wrap(title, 115)), fontsize=13, va="top")
    if options:
        options_text = "Options: " + "  ".join(map(str, options))
        ax_title.text(
            0.0,
            0.08,
            "\n".join(textwrap.wrap(options_text, 145)),
            fontsize=10,
            va="bottom",
        )

    def draw_heatmap(
        ax: Any,
        full_arr: np.ndarray,
        zoom_arr: np.ndarray,
        title_text: str,
        show_xlabel: bool,
        show_interval_labels: bool,
    ) -> None:
        mat = np.vstack([full_arr, zoom_arr])
        ax.imshow(mat, aspect="auto", cmap="viridis", vmin=0, vmax=1, extent=[0, duration, 0, 2])
        ax.set_yticks([0.5, 1.5])
        ax.set_yticklabels(["zoom clip", "full video"], fontsize=10)
        ax.set_xlim(0, duration)
        ax.set_title(title_text, loc="left", fontsize=12, fontweight="bold")
        ax.axvspan(float(interval[0]), float(interval[1]), facecolor="none", edgecolor="red", linewidth=2)
        if show_interval_labels:
            ax.text(float(interval[0]), -0.28, f"{float(interval[0]):.1f}s", color="red", fontsize=9, ha="left")
            ax.text(float(interval[1]), -0.28, f"{float(interval[1]):.1f}s", color="red", fontsize=9, ha="right")
        if show_xlabel:
            ax.set_xlabel("absolute video time (seconds)", fontsize=10)
        else:
            ax.tick_params(labelbottom=False)

    ax_direct = fig.add_subplot(gs[1])
    draw_heatmap(
        ax_direct,
        d_full,
        d_zoom,
        "Direct attention from stage-2 CoT+answer tokens",
        show_xlabel=False,
        show_interval_labels=False,
    )

    ax_rollout = fig.add_subplot(gs[2])
    draw_heatmap(
        ax_rollout,
        r_full,
        r_zoom,
        "Causal attention rollout through stage-2 CoT tokens",
        show_xlabel=True,
        show_interval_labels=True,
    )

    ax_frames = fig.add_subplot(gs[3])
    ax_frames.axis("off")
    try:
        montage = extract_zoom_frames(str(record["video_path"]), interval, frame_count)
        ax_frames.set_title("Zoom-in clip key frames", loc="left", fontsize=12, fontweight="bold")
        ax_frames.imshow(montage)
    except Exception as exc:
        ax_frames.text(0.0, 0.5, f"Could not extract frames: {exc}", fontsize=10)

    ax_text = fig.add_subplot(gs[4])
    ax_text.axis("off")
    stage1 = str(record.get("stage1_output") or "")
    stage1_interval = re.search(r"<interval>\s*(.*?)\s*</interval>", stage1, re.DOTALL)
    interval_text = stage1_interval.group(1).strip() if stage1_interval else str(interval)
    answer_line = f"Stage1 requested zoom: <interval>{interval_text}</interval>    Final answer: {answer or record.get('pred_answer')}"
    meta_line = f"Query tokens: {query_token_count} stage-2 CoT/answer tokens, attention rows averaged over last {layer_window} layers."
    ax_text.text(0.0, 0.78, answer_line, fontsize=12, fontweight="bold")
    ax_text.text(0.0, 0.42, meta_line, fontsize=10)
    ax_text.text(
        0.0,
        0.08,
        "Rows are separated by source: full video context vs. interleaved zoom clip media tokens.",
        fontsize=10,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def build_stage2_prefix(inferencer: Any, record: Dict[str, Any]) -> Tuple[list, Any, Any, Any, Dict[str, Any], bool, List[float]]:
    prompt = str(record.get("prompt") or "")
    if not prompt:
        raise ValueError(f"Record has no prompt: {record.get('sample_id')}")
    video_path = str(record["video_path"])
    stage1_output = str(record["stage1_output"])
    interval = record["interval"]

    cache = inferencer.prepare_stage1_media(video_path, prompt)
    use_audio = bool(cache.use_audio)
    interval_start, interval_end = float(interval[0]), float(interval[1])
    (
        stage2_content,
        s2_audios,
        s2_images,
        s2_videos,
        s2_video_kwargs,
        _stage2_mode,
        _clip_len,
        _audio_len,
        _effective_fps,
    ) = inferencer._prepare_stage2_zoom_mm(video_path, interval_start, interval_end, use_audio)

    full_messages = [
        {"role": "system", "content": [{"type": "text", "text": inferencer.stage2_system_prompt}]},
        {"role": "user", "content": cache.stage1_content},
        {"role": "assistant", "content": [{"type": "text", "text": stage1_output}]},
        {"role": "user", "content": stage2_content},
    ]
    merged_audios = inferencer._merge_mm_list(cache.audios, s2_audios)
    merged_images = inferencer._merge_mm_list(cache.images, s2_images)
    merged_videos = inferencer._merge_mm_list(cache.videos, s2_videos)
    merged_video_kwargs = inferencer._merge_video_kwargs(cache.video_kwargs, s2_video_kwargs)
    video_durations = [float(cache.duration)]
    if s2_videos is not None and len(s2_videos) > 0:
        video_durations.append(max(0.0, interval_end - interval_start))
    return full_messages, merged_audios, merged_images, merged_videos, merged_video_kwargs, use_audio, video_durations


def process_case(inferencer: Any, record: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    model = inferencer.model
    processor = inferencer.processor
    tokenizer = inferencer.tokenizer
    if not getattr(inferencer, "_is_thinker_only", False):
        raise RuntimeError("This visualization script currently expects a thinker-only checkpoint.")

    messages, audios, images, videos, video_kwargs, use_audio, video_durations = build_stage2_prefix(inferencer, record)
    text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    processor_kwargs: Dict[str, Any] = {}
    if inferencer.config.enable_timeanchor_patch:
        processor_kwargs["video_durations"] = video_durations
        processor_kwargs["enable_time_anchors"] = bool(inferencer.config.insert_time_anchors)
    processor_kwargs.update(video_kwargs or {})

    inputs_cpu = processor(
        text=text,
        audio=audios,
        images=images,
        videos=videos,
        return_tensors="pt",
        padding=True,
        use_audio_in_video=use_audio,
        **processor_kwargs,
    )
    prefix_len = int(inputs_cpu["input_ids"].shape[1])
    duration = float(record.get("infer_metadata", {}).get("duration") or video_durations[0])
    media_to_chunk, token_counts, chunk_abs_start, block_count = build_media_chunk_map(
        processor,
        inputs_cpu,
        full_duration=duration,
        zoom_interval=record["interval"],
        seconds_per_chunk=args.seconds_per_chunk,
    )
    if block_count < 2:
        raise RuntimeError(
            f"Expected at least two video blocks (full video and zoom clip), found {block_count}"
        )

    output_token_ids, selected_indices = selected_output_token_indices(
        tokenizer,
        str(record.get("stage2_output") or ""),
        args.max_stage2_tokens,
    )
    if not output_token_ids:
        raise RuntimeError("stage2_output tokenization produced no tokens")
    selected_set = set(selected_indices)

    device = next(model.parameters()).device
    dtype = next((p.dtype for p in model.parameters() if torch.is_floating_point(p)), torch.bfloat16)
    inputs = move_batch(inputs_cpu, device, dtype)

    set_attention_impl(model, args.prefix_attn_implementation)
    model.eval()
    with torch.inference_mode():
        prefix_outputs = model(
            **inputs,
            use_cache=True,
            output_attentions=False,
            return_dict=True,
            use_audio_in_video=use_audio,
        )
    past = prefix_outputs.past_key_values

    set_attention_impl(model, "eager")
    direct_selected: Dict[ChunkKey, float] = defaultdict(float)
    rollout_selected: Dict[ChunkKey, float] = defaultdict(float)
    token_rollouts: List[Dict[ChunkKey, float]] = []
    selected_count = 0

    generated_ids: List[int] = []
    for step, token_id in enumerate(output_token_ids):
        current = torch.tensor([[int(token_id)]], dtype=torch.long, device=device)
        current_total_len = prefix_len + step + 1
        attention_mask = torch.ones((1, current_total_len), dtype=torch.long, device=device)
        with torch.inference_mode():
            outputs = model(
                input_ids=current,
                attention_mask=attention_mask,
                past_key_values=past,
                use_cache=True,
                output_attentions=True,
                return_dict=True,
                use_audio_in_video=use_audio,
            )
        past = outputs.past_key_values
        row = average_attention_row(outputs.attentions, args.layer_window)
        if args.drop_self and len(row) > prefix_len + step:
            row[prefix_len + step] = 0.0

        direct = row_to_chunk_scores(row, media_to_chunk)
        rollout: Dict[ChunkKey, float] = defaultdict(float)
        add_scaled_scores(rollout, direct, 1.0)
        for prev_idx, prev_rollout in enumerate(token_rollouts):
            pos = prefix_len + prev_idx
            if pos < len(row):
                add_scaled_scores(rollout, prev_rollout, float(row[pos]))

        token_rollouts.append(dict(rollout))
        generated_ids.append(int(token_id))
        if step in selected_set:
            selected_count += 1
            add_scaled_scores(direct_selected, direct, 1.0)
            add_scaled_scores(rollout_selected, rollout, 1.0)

    direct_scores = normalize_chunk_scores(
        dict(direct_selected), token_counts, selected_count, per_token=args.per_token
    )
    rollout_scores = normalize_chunk_scores(
        dict(rollout_selected), token_counts, selected_count, per_token=args.per_token
    )
    direct_arrays = scores_to_arrays(
        direct_scores, duration, record["interval"], args.seconds_per_chunk
    )
    rollout_arrays = scores_to_arrays(
        rollout_scores, duration, record["interval"], args.seconds_per_chunk
    )

    return {
        "sample_id": record.get("sample_id"),
        "prefix_len": prefix_len,
        "stage2_tokens": len(output_token_ids),
        "selected_query_tokens": selected_count,
        "media_tokens": len(media_to_chunk),
        "media_chunks": len(token_counts),
        "chunk_abs_start": {f"{k[0]}:{k[1]}": v for k, v in chunk_abs_start.items()},
        "direct_scores": {f"{k[0]}:{k[1]}": v for k, v in direct_scores.items()},
        "rollout_scores": {f"{k[0]}:{k[1]}": v for k, v in rollout_scores.items()},
        "direct_arrays": direct_arrays,
        "rollout_arrays": rollout_arrays,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions",
        type=Path,
        default=REPO_ROOT / "evalkit" / "output" / "omnivideobench_v2_700" / "predictions.jsonl",
    )
    parser.add_argument(
        "--model-path",
        default="/path/to/OmniReasoner-checkpoint",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "evalkit" / "output" / "zoom_attention_rollout",
    )
    parser.add_argument("--sample-id", action="append", default=None)
    parser.add_argument("--max-cases", type=int, default=3)
    parser.add_argument("--max-stage2-tokens", type=int, default=256)
    parser.add_argument("--layer-window", type=int, default=8)
    parser.add_argument("--seconds-per-chunk", type=float, default=2.0)
    parser.add_argument("--frame-count", type=int, default=5)
    parser.add_argument("--fast-max-frames", type=int, default=512)
    parser.add_argument("--slow-max-frames", type=int, default=60)
    parser.add_argument("--fast-fps", type=float, default=1.0)
    parser.add_argument("--slow-fps", type=float, default=2.0)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--prefix-attn-implementation", default="flash_attention_2")
    parser.add_argument("--disable-timeanchor-patch", action="store_true")
    parser.add_argument("--disable-time-anchors", action="store_true")
    parser.add_argument("--no-audio-in-video", action="store_true")
    parser.add_argument("--no-per-token", dest="per_token", action="store_false")
    parser.set_defaults(per_token=True)
    parser.add_argument("--keep-self", dest="drop_self", action="store_false")
    parser.set_defaults(drop_self=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cases = load_cases(args.predictions, args.sample_id, args.max_cases)
    if not cases:
        raise RuntimeError(f"No usable zoom cases found in {args.predictions}")

    from omnireasoner_infer import OmniReasonerInfer

    inferencer = OmniReasonerInfer.from_pretrained(
        pretrained=str(args.model_path),
        device="cuda",
        device_map=args.device_map,
        attn_implementation=args.prefix_attn_implementation,
        use_two_stage=True,
        fast_fps=args.fast_fps,
        fast_max_frames=args.fast_max_frames,
        slow_fps=args.slow_fps,
        slow_max_frames=args.slow_max_frames,
        use_audio_in_video=not args.no_audio_in_video,
        enable_timeanchor_patch=not args.disable_timeanchor_patch,
        insert_time_anchors=not args.disable_time_anchors,
    )

    manifest = []
    for idx, record in enumerate(cases):
        sample_id = str(record.get("sample_id") or f"case_{idx}")
        print(f"[{idx + 1}/{len(cases)}] processing {sample_id}", flush=True)
        result = process_case(inferencer, record, args)
        out_png = args.output_dir / f"{idx:02d}_{sanitize_filename(sample_id)}.png"
        plot_case(
            record,
            result["direct_arrays"],
            result["rollout_arrays"],
            out_png,
            query_token_count=int(result["selected_query_tokens"]),
            layer_window=args.layer_window,
            frame_count=args.frame_count,
        )
        json_payload = dict(result)
        json_payload.pop("direct_arrays", None)
        json_payload.pop("rollout_arrays", None)
        out_json = out_png.with_suffix(".json")
        with out_json.open("w", encoding="utf-8") as f:
            json.dump(json_payload, f, ensure_ascii=False, indent=2)
        manifest.append({"sample_id": sample_id, "figure": str(out_png), "metadata": str(out_json)})
        print(f"wrote {out_png}", flush=True)

    with (args.output_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
