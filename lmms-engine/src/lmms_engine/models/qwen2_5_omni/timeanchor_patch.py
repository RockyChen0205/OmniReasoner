"""
用途: TimeAnchor Monkey Patch for Qwen2.5-Omni Model

主要逻辑:
- 支持在视频的每个 2s chunk 开头插入 <X seconds> 时间戳
- 支持 fps 为列表形式（每个视频可以有不同的 fps）
- 支持 video_durations 参数来计算 TimeAnchor 数量
- 通过 enable_time_anchors 参数控制是否启用 TimeAnchor

输入:
- enable_time_anchors: 是否启用 TimeAnchor 功能（默认 True）
- video_durations: 每个视频的时长列表

输出:
- 修改后的 Qwen2.5-Omni processor 和 model 方法
"""

import math
import os
import re
from functools import wraps
from typing import Optional

import numpy as np
import torch
from transformers import BatchFeature, PreTrainedModel, Qwen2_5OmniProcessor
from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import (
    Qwen2_5OmniThinkerForConditionalGeneration,
)
from transformers.models.qwen2_5_omni.processing_qwen2_5_omni import (
    Qwen2_5OmniProcessorKwargs,
)

from lmms_engine.models.monkey_patch import MONKEY_PATCHER
from lmms_engine.utils.logging_utils import Logging


def _debug_enabled() -> bool:
    """Return True when DEBUG_MODE is enabled (case-insensitive)."""
    v = str(os.getenv("DEBUG_MODE", "")).strip().lower()
    return v in {"1", "true", "yes", "y", "on"}


def _get_rank() -> int:
    """Best-effort rank getter; returns 0 when distributed is unavailable/uninitialized."""
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return dist.get_rank()
    except Exception:
        pass
    return 0


def _log(msg: str) -> None:
    """
    Logging helper to avoid stdout blocking:
    - Only logs when DEBUG_MODE=1
    - By default logs only on rank0 (set OMNI_DEBUG_ALL_RANKS=1 to log on every rank)
    """
    if not _debug_enabled():
        return
    all_ranks = str(os.getenv("OMNI_DEBUG_ALL_RANKS", "")).strip().lower() in {
        "1", "true", "yes", "y", "on",
    }
    rank = _get_rank()
    if (not all_ranks) and rank != 0:
        return
    print(f"[OMNI_DEBUG][rank{rank}] {msg}")


def _find_token_from(tokens, token_id: int, start: int) -> Optional[int]:
    for idx in range(max(start, 0), len(tokens)):
        if tokens[idx] == token_id:
            return idx
    return None


def _find_audio_video_block_start(
    input_tokens,
    st: int,
    vision_start_token_id: int,
    audio_start_token_id: int,
):
    vision_bos_pos = _find_token_from(input_tokens, vision_start_token_id, st)
    if vision_bos_pos is None:
        return None, None
    audio_bos_pos = _find_token_from(input_tokens, audio_start_token_id, vision_bos_pos + 1)
    if audio_bos_pos is None:
        return vision_bos_pos, None
    return vision_bos_pos, audio_bos_pos


# ============================================================================
# Save original methods
# ============================================================================

_original_replace_multimodal_special_tokens = None
_original_qwen2_5_omni_processor_call = None
_original_get_rope_index = None


# ============================================================================
# Patch 1: patched_replace_multimodal_special_tokens
# ============================================================================

def patched_replace_multimodal_special_tokens(
    self,
    text,
    audio_lengths,
    image_grid_thw,
    video_grid_thw,
    video_second_per_grid,
    use_audio_in_video,
    position_id_per_seconds,
    seconds_per_chunk,
    # 新增参数：用于 TimeAnchor 功能
    enable_time_anchors=True,
    video_durations=None,
):
    """
    扩展的 replace_multimodal_special_tokens 方法，支持 TimeAnchor 插入

    TimeAnchor 设计：
    - 在每个 2s chunk 的开始位置插入 <X.X seconds> 时间戳
    - 即使某个 chunk 没有视频帧（长视频稀疏采样），也生成对应的时间戳
    - 与 Qwen2.5-Omni 的音视频 chunk 机制完美对齐
    """
    # 如果不启用 TimeAnchor，直接调用原始方法
    if not enable_time_anchors:
        return _original_replace_multimodal_special_tokens(
            self,
            text,
            audio_lengths,
            image_grid_thw,
            video_grid_thw,
            video_second_per_grid,
            use_audio_in_video,
            position_id_per_seconds,
            seconds_per_chunk,
        )

    merge_length_image = self.image_processor.merge_size**2
    merge_length_video = self.video_processor.merge_size**2

    # 将 video_durations 转换为迭代器
    video_duration_iter = iter(video_durations) if video_durations else iter([])

    processed_text = []
    for sample in text:
        positions = []
        special_tokens = [
            re.escape(tok)
            for tok in [self.audio_token, self.image_token, self.video_token]
        ]
        pattern = "|".join(special_tokens)
        positions = sorted(
            [(match.start(), match.group()) for match in re.finditer(pattern, sample)]
        )
        positions.sort(key=lambda x: x[0])

        for _, special_token in positions:
            if special_token == self.audio_token:
                audio_len = next(audio_lengths)
                sample = sample.replace(
                    self.audio_token, "<|audio_placeholder|>" * audio_len, 1
                )
                _log(f"Audio token length (no TimeAnchor): {audio_len}")
            elif special_token == self.image_token:
                image_seq_length = next(image_grid_thw).prod() // merge_length_image
                sample = sample.replace(
                    self.image_token, "<|image_placeholder|>" * image_seq_length, 1
                )
                _log(f"Image token length: {image_seq_length}")
            elif special_token == self.video_token:
                if not use_audio_in_video:
                    video_seq_length = next(video_grid_thw).prod() // merge_length_video
                    sample = sample.replace(
                        self.video_token, "<|video_placeholder|>" * video_seq_length, 1
                    )
                    _log(f"Video token length (no TimeAnchor, no audio): {video_seq_length}")
                else:
                    # 使用带音频的视频模式 + TimeAnchor
                    audio_token_indices = np.arange(next(audio_lengths))
                    curr_video_grid_thw = next(video_grid_thw)
                    height = curr_video_grid_thw[1] // self.video_processor.merge_size
                    width = curr_video_grid_thw[2] // self.video_processor.merge_size
                    video_token_indices = np.arange(curr_video_grid_thw[0]).reshape(-1, 1, 1)
                    video_token_indices = np.broadcast_to(
                        video_token_indices,
                        (video_token_indices.shape[0], height, width),
                    ).reshape(-1)
                    video_token_indices = (
                        video_token_indices
                        * next(video_second_per_grid)
                        * position_id_per_seconds
                    )

                    tokens_per_chunk = int(position_id_per_seconds * seconds_per_chunk)
                    video_chunk_indexes = self.get_chunked_index(
                        video_token_indices, tokens_per_chunk
                    )
                    audio_chunk_indexes = self.get_chunked_index(
                        audio_token_indices, tokens_per_chunk
                    )

                    # 获取当前视频的时长，计算需要多少个 TimeAnchor。
                    # 不能只信任 video_duration：当 duration 因 fps/边界取整略小于真实覆盖区间时，
                    # 最后一个不足 2s 的 audio chunk 会被整块丢掉，表现为 diff == audio_len % 50。
                    chunk_count_from_mm = max(
                        len(video_chunk_indexes), len(audio_chunk_indexes)
                    )
                    video_duration = None
                    try:
                        video_duration = next(video_duration_iter)
                        duration_time_chunks = max(
                            1, int(math.ceil(video_duration / seconds_per_chunk))
                        )
                        total_time_chunks = max(
                            duration_time_chunks, chunk_count_from_mm
                        )
                        _log(
                            "[DEBUG_TIMEANCHOR] "
                            f"video_duration: {video_duration}s, "
                            f"duration_time_chunks: {duration_time_chunks}, "
                            f"chunk_count_from_mm: {chunk_count_from_mm}, "
                            f"final_total_time_chunks: {total_time_chunks}"
                        )
                    except StopIteration:
                        # 如果没有提供时长，根据 multimodal chunk 数量推断。
                        total_time_chunks = chunk_count_from_mm
                        _log(
                            "[DEBUG_TIMEANCHOR] No video_duration provided, "
                            f"using max(video_chunks, audio_chunks): {total_time_chunks}"
                        )

                    # TimeAnchor 稀疏化/上限：避免长视频插入过多 marker 拖慢 tokenizer/CPU
                    # - 不改变 2s chunk 的音视频占位符结构，只减少 marker 的数量
                    # - 默认上限 128，可通过 MAX_TIME_ANCHORS 覆盖；设置为 0/负数表示不限制
                    max_time_anchors_env = str(
                        os.getenv("MAX_TIME_ANCHORS", "128")
                    ).strip()
                    try:
                        max_time_anchors = int(max_time_anchors_env)
                    except Exception:
                        max_time_anchors = 128
                    if max_time_anchors <= 0:
                        max_time_anchors = None
                    stride = 1
                    if (
                        max_time_anchors is not None
                        and total_time_chunks > max_time_anchors
                    ):
                        stride = int(math.ceil(total_time_chunks / max_time_anchors))
                        stride = max(1, stride)
                    inserted_markers = 0
                    skipped_empty_chunks = 0

                    # 可选：跳过“video/audio 都为空”的 chunk 的 TimeAnchor，减少上下文占用。
                    # 默认开启；如需保持旧行为可设置 TIMEANCHOR_SKIP_EMPTY_CHUNKS=0
                    skip_empty_chunks = str(
                        os.getenv("TIMEANCHOR_SKIP_EMPTY_CHUNKS", "1")
                    ).strip().lower() in {"1", "true", "yes", "y", "on"}

                    placeholder_string = self.vision_bos_token + self.audio_bos_token

                    # 计算总的 video 和 audio token 长度
                    total_video_tokens = 0
                    total_audio_tokens = 0

                    # 严格按时间轴生成 TimeAnchor，确保时间线完整
                    for j in range(total_time_chunks):
                        chunk_start_time = j * seconds_per_chunk

                        video_seq_length = 0
                        if j < len(video_chunk_indexes):
                            video_seq_length = (
                                video_chunk_indexes[j][1] - video_chunk_indexes[j][0]
                            )
                        audio_seq_length = 0
                        if j < len(audio_chunk_indexes):
                            audio_seq_length = (
                                audio_chunk_indexes[j][1] - audio_chunk_indexes[j][0]
                            )

                        # 与 baseline 语义更接近：空 chunk（无 video/audio）可不插 marker
                        if skip_empty_chunks and video_seq_length == 0 and audio_seq_length == 0:
                            skipped_empty_chunks += 1
                            continue

                        # 插入 TimeAnchor 文本 token（稀疏化）
                        # 始终保留第一个与最后一个 marker，便于粗定位；中间按 stride 采样
                        if (
                            j == 0
                            or j == total_time_chunks - 1
                            or (stride > 1 and j % stride == 0)
                            or stride == 1
                        ):
                            time_anchor = f"<{int(chunk_start_time)} seconds>"
                            placeholder_string += time_anchor
                            inserted_markers += 1

                        if video_seq_length > 0:
                            placeholder_string += (
                                "<|video_placeholder|>" * video_seq_length
                            )
                            total_video_tokens += video_seq_length
                        if audio_seq_length > 0:
                            placeholder_string += (
                                "<|audio_placeholder|>" * audio_seq_length
                            )
                            total_audio_tokens += audio_seq_length

                    placeholder_string += self.audio_eos_token + self.vision_eos_token

                    _log(
                        f"Total video tokens: {total_video_tokens}, Total audio tokens: {total_audio_tokens}"
                    )
                    duration_str = (
                        f"{video_duration}s"
                        if video_duration is not None
                        else "unknown"
                    )
                    _log(
                        f"Inserted {inserted_markers}/{total_time_chunks} TimeAnchors for video duration {duration_str} (chunk size: {seconds_per_chunk}s, stride: {stride}, skip_empty_chunks={skip_empty_chunks}, skipped_empty_chunks={skipped_empty_chunks})"
                    )
                    
                    sample = sample.replace(
                        self.vision_bos_token + self.video_token + self.vision_eos_token,
                        placeholder_string,
                        1,
                    )

        sample = sample.replace("<|audio_placeholder|>", self.audio_token)
        sample = sample.replace("<|image_placeholder|>", self.image_token)
        sample = sample.replace("<|video_placeholder|>", self.video_token)

        _log("replace_multimodal_special_tokens completed")
        processed_text.append(sample)

    return processed_text


# ============================================================================
# Patch 2: patched_qwen2_5_omni_processor_call
# ============================================================================

def patched_qwen2_5_omni_processor_call(
    self, text=None, images=None, videos=None, audio=None, **kwargs
):
    """
    修改后的 Qwen2_5OmniProcessor.__call__ 方法

    新增功能：
    1. 支持 fps 为列表（每个视频可以有不同的 fps）
    2. 支持 TimeAnchor 功能（通过 enable_time_anchors 和 video_durations 参数）
    """
    if text is None:
        raise ValueError("You need to specify either a `text` input to process.")

    # 提取 TimeAnchor 相关参数
    enable_time_anchors = kwargs.pop("enable_time_anchors", True)
    video_durations = kwargs.pop("video_durations", None)

    output_kwargs = self._merge_kwargs(
        Qwen2_5OmniProcessorKwargs,
        tokenizer_init_kwargs=self.tokenizer.init_kwargs,
        **kwargs,
    )

    seconds_per_chunk = output_kwargs["videos_kwargs"].pop("seconds_per_chunk")
    position_id_per_seconds = output_kwargs["videos_kwargs"].pop("position_id_per_seconds")
    use_audio_in_video = output_kwargs["videos_kwargs"].pop("use_audio_in_video")

    if audio is not None:
        output_kwargs["audio_kwargs"]["padding"] = "max_length"
        audio_inputs = self.feature_extractor(audio, **output_kwargs["audio_kwargs"])
        audio_inputs["feature_attention_mask"] = audio_inputs.pop("attention_mask")
        audio_inputs["input_features"] = audio_inputs.pop("input_features")
        input_lengths = (audio_inputs["feature_attention_mask"].sum(-1) - 1) // 2 + 1
        audio_lengths = iter((input_lengths - 2) // 2 + 1)
        _log(f"Audio input lengths: {input_lengths.tolist()}")
        audio_lengths = iter((input_lengths - 2) // 2 + 1)
    else:
        audio_inputs = {}
        audio_lengths = iter([])

    if images is not None:
        images_inputs = self.image_processor(images=images, **output_kwargs["images_kwargs"])
        image_grid_thw = iter(images_inputs["image_grid_thw"])
        _log(f"Image grid_thw: {images_inputs['image_grid_thw'].tolist()}")
    else:
        images_inputs = {}
        image_grid_thw = iter([])

    if videos is not None:
        # 检测并保持已 resize 的视频分辨率
        if isinstance(videos, list) and len(videos) > 0 and hasattr(videos[0], "shape"):
            _, _, h, w = videos[0].shape
            actual_pixels = h * w
            output_kwargs["videos_kwargs"]["size"] = {
                "shortest_edge": actual_pixels,
                "longest_edge": actual_pixels,
            }

        videos_inputs = self.video_processor(videos=videos, **output_kwargs["videos_kwargs"])

        fps = output_kwargs["videos_kwargs"].get("fps", 2.0)
        video_grid_thw = videos_inputs["video_grid_thw"]

        # 支持 fps 为列表的情况
        if isinstance(fps, list):
            if len(fps) != len(video_grid_thw):
                raise ValueError(
                    "fps list length must match the number of videos. "
                    f"got fps={len(fps)}, videos={len(video_grid_thw)}"
                )
            second_per_grid_ts = [
                self.video_processor.temporal_patch_size / current_fps
                for current_fps in fps
            ]
        else:
            second_per_grid_ts = [self.video_processor.temporal_patch_size / fps] * len(video_grid_thw)
        videos_inputs["video_second_per_grid"] = second_per_grid_ts

        if video_durations is not None:
            if not isinstance(video_durations, list):
                raise ValueError(
                    "video_durations must be a list when provided, "
                    f"got type={type(video_durations)}"
                )
            if len(video_durations) != len(video_grid_thw):
                raise ValueError(
                    "video_durations length must match the number of videos. "
                    f"got durations={len(video_durations)}, videos={len(video_grid_thw)}"
                )

        try:
            _log(f"Video grid_thw: {video_grid_thw.tolist()}, fps: {fps}, second_per_grid_ts: {second_per_grid_ts}")
        except Exception:
            _log(f"Video grid_thw: {video_grid_thw}, fps: {fps}, second_per_grid_ts: {second_per_grid_ts}")
        video_grid_thw = iter(video_grid_thw)
        video_second_per_grid = iter(second_per_grid_ts)
    else:
        videos_inputs = {}
        video_grid_thw = iter([])
        video_second_per_grid = iter([])

    if not isinstance(text, list):
        text = [text]

    if images is not None or videos is not None or audio is not None:
        text = self.replace_multimodal_special_tokens(
            text,
            audio_lengths,
            image_grid_thw,
            video_grid_thw,
            video_second_per_grid=video_second_per_grid,
            use_audio_in_video=use_audio_in_video,
            position_id_per_seconds=position_id_per_seconds,
            seconds_per_chunk=seconds_per_chunk,
            # TimeAnchor 参数
            enable_time_anchors=enable_time_anchors,
            video_durations=video_durations,
        )

    texts_inputs = self.tokenizer(text, **output_kwargs["text_kwargs"])

    return BatchFeature(
        data={**texts_inputs, **images_inputs, **videos_inputs, **audio_inputs},
        tensor_type=kwargs.get("return_tensors"),
    )


# ============================================================================
# Patch 3: patched_get_rope_index
# ============================================================================

def patched_get_rope_index(
    self,
    input_ids: torch.LongTensor,
    image_grid_thw=None,
    video_grid_thw=None,
    attention_mask=None,
    use_audio_in_video: bool = False,
    audio_seqlens=None,
    second_per_grids=None,
    debug_sample_id=None,
):
    """
    修改后的 get_rope_index 方法，支持 TimeAnchor tokens

    TimeAnchor 是普通文本 tokens，格式如 <0 seconds>, <2 seconds> 等
    被插入到每个 audio/video chunk 之前，用于标记时间信息
    """
    spatial_merge_size = self.spatial_merge_size
    image_token_id = self.config.image_token_id
    video_token_id = self.config.video_token_id
    audio_token_id = self.config.audio_token_id
    vision_start_token_id = self.config.vision_start_token_id
    audio_start_token_id = self.config.audio_start_token_id
    position_id_per_seconds = self.config.position_id_per_seconds
    seconds_per_chunk = self.config.seconds_per_chunk

    mrope_position_deltas = []
    if input_ids is not None and (image_grid_thw is not None or video_grid_thw is not None):
        total_input_ids = input_ids
        if attention_mask is not None:
            attention_mask = attention_mask == 1
        position_ids = torch.ones(
            3, input_ids.shape[0], input_ids.shape[1],
            dtype=input_ids.dtype, device=input_ids.device,
        )
        image_idx, video_idx, audio_idx = 0, 0, 0
        
        for i, input_ids in enumerate(total_input_ids):
            sample_debug_id = None
            if debug_sample_id is not None:
                try:
                    if isinstance(debug_sample_id, (list, tuple)):
                        if i < len(debug_sample_id):
                            sample_debug_id = debug_sample_id[i]
                    else:
                        sample_debug_id = debug_sample_id
                except Exception:
                    sample_debug_id = None
            if attention_mask is not None:
                input_ids = input_ids[attention_mask[i]]
            image_nums, video_nums, audio_nums = 0, 0, 0
            vision_start_indices = torch.argwhere(input_ids == vision_start_token_id).squeeze(1)
            vision_tokens = input_ids[vision_start_indices + 1]
            audio_nums = torch.sum(input_ids == audio_start_token_id)
            image_nums = (vision_tokens == image_token_id).sum()
            video_nums = (
                (vision_tokens == audio_start_token_id).sum()
                if use_audio_in_video
                else (vision_tokens == video_token_id).sum()
            )
            input_tokens = input_ids.tolist()
            llm_pos_ids_list: list = []
            st = 0
            remain_images, remain_videos, remain_audios = image_nums, video_nums, audio_nums
            multimodal_nums = (
                image_nums + audio_nums
                if use_audio_in_video
                else image_nums + video_nums + audio_nums
            )
            
            for _ in range(multimodal_nums):
                st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                
                if image_token_id in input_tokens and remain_images > 0:
                    ed_image = input_tokens.index(image_token_id, st)
                else:
                    ed_image = len(input_tokens) + 1
                if video_token_id in input_tokens and remain_videos > 0:
                    ed_video = input_tokens.index(video_token_id, st)
                else:
                    ed_video = len(input_tokens) + 1
                if audio_token_id in input_tokens and remain_audios > 0:
                    ed_audio = input_tokens.index(audio_token_id, st)
                else:
                    ed_audio = len(input_tokens) + 1
                min_ed = min(ed_image, ed_video, ed_audio)

                # 独立音频处理（无 TimeAnchor 情况）
                if min_ed == ed_audio and (not use_audio_in_video or min_ed != ed_video):
                    text_len = min_ed - st - 1
                    if text_len > 0:
                        st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                        llm_pos_ids_list.append(torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx)
                    elif text_len < 0:
                        print(f"[WARNING] text_len={text_len} < 0 in audio branch")
                        continue

                    st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                    bos_len = 1
                    llm_pos_ids_list.append(torch.arange(bos_len).view(1, -1).expand(3, -1) + st_idx)

                    st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                    audio_len = ((audio_seqlens[audio_idx] - 1) // 2 + 1 - 2) // 2 + 1
                    llm_pos_ids = torch.arange(audio_len).view(1, -1).expand(3, -1) + st_idx
                    llm_pos_ids_list.append(llm_pos_ids)

                    st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                    eos_len = 1
                    llm_pos_ids_list.append(torch.arange(eos_len).view(1, -1).expand(3, -1) + st_idx)

                    st += text_len + bos_len + audio_len + eos_len
                    audio_idx += 1
                    remain_audios -= 1

                elif min_ed == ed_image:
                    text_len = min_ed - st - 1
                    if text_len > 0:
                        st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                        llm_pos_ids_list.append(torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx)
                    elif text_len < 0:
                        print(f"[WARNING] text_len={text_len} < 0 in image branch")
                        continue

                    st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                    bos_len = 1
                    llm_pos_ids_list.append(torch.arange(bos_len).view(1, -1).expand(3, -1) + st_idx)

                    st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                    grid_t = image_grid_thw[image_idx][0]
                    grid_hs = image_grid_thw[:, 1]
                    grid_ws = image_grid_thw[:, 2]
                    t_index = (torch.arange(grid_t) * 1 * position_id_per_seconds).long()
                    llm_pos_ids = self.get_llm_pos_ids_for_vision(
                        st_idx, image_idx, spatial_merge_size, t_index, grid_hs, grid_ws
                    )
                    image_len = image_grid_thw[image_idx].prod() // (spatial_merge_size**2)
                    llm_pos_ids_list.append(llm_pos_ids)

                    st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                    eos_len = 1
                    llm_pos_ids_list.append(torch.arange(eos_len).view(1, -1).expand(3, -1) + st_idx)

                    st += text_len + bos_len + image_len + eos_len
                    image_idx += 1
                    remain_images -= 1

                elif min_ed == ed_video and not use_audio_in_video:
                    text_len = min_ed - st - 1
                    if text_len > 0:
                        st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                        llm_pos_ids_list.append(torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx)
                    elif text_len < 0:
                        print(f"[WARNING] text_len={text_len} < 0 in video branch")
                        continue

                    st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                    bos_len = 1
                    llm_pos_ids_list.append(torch.arange(bos_len).view(1, -1).expand(3, -1) + st_idx)

                    st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                    grid_t = video_grid_thw[video_idx][0]
                    grid_hs = video_grid_thw[:, 1]
                    grid_ws = video_grid_thw[:, 2]
                    t_index = (
                        torch.arange(grid_t)
                        * second_per_grids[video_idx].cpu().float()
                        * position_id_per_seconds
                    ).long()
                    llm_pos_ids = self.get_llm_pos_ids_for_vision(
                        st_idx, video_idx, spatial_merge_size, t_index, grid_hs, grid_ws
                    )
                    video_len = video_grid_thw[video_idx].prod() // (spatial_merge_size**2)
                    llm_pos_ids_list.append(llm_pos_ids)

                    st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                    eos_len = 1
                    llm_pos_ids_list.append(torch.arange(eos_len).view(1, -1).expand(3, -1) + st_idx)

                    st += text_len + bos_len + video_len + eos_len
                    video_idx += 1
                    remain_videos -= 1

                elif min_ed == ed_video and use_audio_in_video:
                    # 支持 TimeAnchor 的处理分支
                    audio_len = ((audio_seqlens[audio_idx] - 1) // 2 + 1 - 2) // 2 + 1
                    grid_t = video_grid_thw[video_idx][0]
                    grid_hs = video_grid_thw[:, 1]
                    grid_ws = video_grid_thw[:, 2]
                    video_len = video_grid_thw[video_idx].prod() // (spatial_merge_size**2)

                    vision_bos_pos, audio_bos_pos = _find_audio_video_block_start(
                        input_tokens,
                        st,
                        vision_start_token_id,
                        audio_start_token_id,
                    )
                    if vision_bos_pos is None:
                        print(
                            f"[WARNING patched_get_rope_index] failed to find vision_bos, "
                            f"st={st}, min_ed={min_ed}, sample_idx={i}, sample_id={sample_debug_id}"
                        )
                        vision_bos_pos = st
                    text_len = vision_bos_pos - st

                    # 为 vision_bos 之前的文本分配位置编码
                    if text_len > 0:
                        st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                        llm_pos_ids_list.append(torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx)
                    elif text_len < 0:
                        nearby = input_tokens[max(0, st - 4) : min(len(input_tokens), st + 12)]
                        print(
                            f"[WARNING patched_get_rope_index] text_len={text_len} < 0, "
                            f"st={st}, vision_bos_pos={vision_bos_pos}, sample_idx={i}, "
                            f"sample_id={sample_debug_id}, nearby_tokens={nearby}"
                        )
                        text_len = 0

                    if audio_bos_pos is None:
                        audio_bos_pos = min(vision_bos_pos + 1, len(input_tokens) - 1)
                        print(
                            f"[WARNING patched_get_rope_index] failed to find audio_bos, "
                            f"vision_bos_pos={vision_bos_pos}, sample_idx={i}, sample_id={sample_debug_id}"
                        )

                    # 为 vision_bos 和 audio_bos 分配位置编码
                    st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                    bos_len = 1
                    llm_pos_ids_list.append(torch.arange(bos_len).view(1, -1).expand(3, -1) + st_idx)
                    llm_pos_ids_list.append(torch.arange(bos_len).view(1, -1).expand(3, -1) + st_idx)

                    # 计算 audio 和 video 的时间相关位置编码
                    st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                    audio_llm_pos_ids = torch.arange(audio_len).view(1, -1).expand(3, -1) + st_idx

                    t_index = (
                        torch.arange(grid_t)
                        * second_per_grids[video_idx].cpu().float()
                        * position_id_per_seconds
                    ).long()
                    video_llm_pos_ids = self.get_llm_pos_ids_for_vision(
                        st_idx, video_idx, spatial_merge_size, t_index, grid_hs, grid_ws
                    )

                    # 按真实 token 序列扫描当前 multimodal block
                    current_pos = min(audio_bos_pos + 1, len(input_tokens))
                    video_pos_idx = 0
                    audio_pos_idx = 0
                    time_anchor_tokens = []
                    pos = current_pos

                    while pos < len(input_tokens) and (
                        video_pos_idx < video_len or audio_pos_idx < audio_len
                    ):
                        tok = input_tokens[pos]

                        if tok == video_token_id:
                            # 先处理之前累积的 TimeAnchor tokens
                            if time_anchor_tokens:
                                tm_len = len(time_anchor_tokens)
                                st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                                llm_pos_ids_list.append(torch.arange(tm_len).view(1, -1).expand(3, -1) + st_idx)
                                time_anchor_tokens = []

                            # 为 video token 分配位置编码
                            if video_pos_idx < video_len:
                                llm_pos_ids_list.append(video_llm_pos_ids[:, video_pos_idx : video_pos_idx + 1])
                                video_pos_idx += 1
                            else:
                                st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                                llm_pos_ids_list.append(torch.arange(1).view(1, -1).expand(3, -1) + st_idx)
                            pos += 1

                        elif tok == audio_token_id:
                            # 先处理之前累积的 TimeAnchor tokens
                            if time_anchor_tokens:
                                tm_len = len(time_anchor_tokens)
                                st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                                llm_pos_ids_list.append(torch.arange(tm_len).view(1, -1).expand(3, -1) + st_idx)
                                time_anchor_tokens = []

                            # 为 audio token 分配位置编码
                            if audio_pos_idx < audio_len:
                                llm_pos_ids_list.append(audio_llm_pos_ids[:, audio_pos_idx : audio_pos_idx + 1])
                                audio_pos_idx += 1
                            else:
                                st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                                llm_pos_ids_list.append(torch.arange(1).view(1, -1).expand(3, -1) + st_idx)
                            pos += 1

                        else:
                            # TimeAnchor 或其他文本 token
                            time_anchor_tokens.append(tok)
                            pos += 1

                    # 处理最后可能剩余的 TimeAnchor tokens
                    if time_anchor_tokens:
                        tm_len = len(time_anchor_tokens)
                        st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                        llm_pos_ids_list.append(torch.arange(tm_len).view(1, -1).expand(3, -1) + st_idx)

                    region_end = pos

                    # 为 audio_eos 和 vision_eos 分配位置编码
                    st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                    eos_len = 1
                    if region_end < len(input_tokens):
                        llm_pos_ids_list.append(torch.arange(eos_len).view(1, -1).expand(3, -1) + st_idx)
                        region_end += 1
                    if region_end < len(input_tokens):
                        llm_pos_ids_list.append(torch.arange(eos_len).view(1, -1).expand(3, -1) + st_idx)
                        region_end += 1

                    if video_pos_idx != video_len or audio_pos_idx != audio_len:
                        print(
                            f"[WARNING patched_get_rope_index] block scan incomplete: "
                            f"video_pos_idx={video_pos_idx}/{video_len}, audio_pos_idx={audio_pos_idx}/{audio_len}, "
                            f"st={st}, region_end={region_end}, sample_idx={i}, sample_id={sample_debug_id}"
                        )

                    st = region_end
                    audio_idx += 1
                    video_idx += 1
                    remain_videos -= 1
                    remain_audios -= 1

            # 处理剩余的文本
            if st < len(input_tokens):
                st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                text_len = len(input_tokens) - st
                if text_len > 0:
                    llm_pos_ids_list.append(torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx)

            llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)

            if attention_mask is not None:
                expected_len = int(attention_mask[i].sum().item())
                actual_len = int(llm_positions.shape[-1])
                if actual_len != expected_len:
                    print(
                        f"[WARNING patched_get_rope_index] llm_positions_len={actual_len} != expected_len={expected_len}, "
                        f"sample_idx={i}, image_idx={image_idx}, video_idx={video_idx}, audio_idx={audio_idx}, "
                        f"use_audio_in_video={use_audio_in_video}, sample_id={sample_debug_id}"
                    )
                    if actual_len > expected_len:
                        llm_positions = llm_positions[:, :expected_len]
                    else:
                        pad_start = int(llm_positions.max().item()) + 1 if llm_positions.numel() > 0 else 0
                        pad = (
                            torch.arange(
                                expected_len - actual_len,
                                device=llm_positions.device,
                                dtype=llm_positions.dtype,
                            )
                            .view(1, -1)
                            .expand(3, -1)
                            + pad_start
                        )
                        llm_positions = torch.cat([llm_positions, pad], dim=1)
                position_ids[..., i, attention_mask[i]] = llm_positions.to(position_ids.device)
            else:
                position_ids[..., i, :] = llm_positions.to(position_ids.device)
            mrope_position_deltas.append(llm_positions.max() + 1 - len(input_ids))
        
        mrope_position_deltas = torch.tensor(mrope_position_deltas).unsqueeze(1).to(device=input_ids.device)
        return position_ids, mrope_position_deltas
    else:
        position_ids = attention_mask.long().cumsum(-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 1)
        position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)
        max_position_ids = position_ids.max(0, keepdim=False)[0].max(-1, keepdim=True)[0]
        mrope_position_deltas = max_position_ids + 1 - attention_mask.shape[-1]
        return position_ids, mrope_position_deltas


# ============================================================================
# Apply TimeAnchor Patch
# ============================================================================

@MONKEY_PATCHER.register("qwen2_5_omni", "timeanchor")
@MONKEY_PATCHER.register("qwen2_5_omni_thinker", "timeanchor")
def apply_timeanchor_patch(
    model: PreTrainedModel = None,
    enable_time_anchors: bool = True,
    **kwargs,
) -> None:
    """
    Apply TimeAnchor patches to Qwen2.5-Omni model components.
    
    Args:
        model: The model instance to apply patches to.
        enable_time_anchors: Whether to enable TimeAnchor functionality.
            If False, the patches will still be applied but TimeAnchors will be disabled.
    
    Features:
    1. TimeAnchor insertion: Adds <X seconds> timestamps at the beginning of each 2s chunk
    2. fps list support: Each video can have different fps
    3. Position encoding for TimeAnchor tokens
    """
    global _original_replace_multimodal_special_tokens
    global _original_qwen2_5_omni_processor_call
    global _original_get_rope_index
    
    # Save original methods if not already saved
    if _original_replace_multimodal_special_tokens is None:
        _original_replace_multimodal_special_tokens = Qwen2_5OmniProcessor.replace_multimodal_special_tokens
    if _original_qwen2_5_omni_processor_call is None:
        _original_qwen2_5_omni_processor_call = Qwen2_5OmniProcessor.__call__
    if _original_get_rope_index is None:
        _original_get_rope_index = Qwen2_5OmniThinkerForConditionalGeneration.get_rope_index
    
    # Apply patches
    Qwen2_5OmniProcessor.replace_multimodal_special_tokens = patched_replace_multimodal_special_tokens
    Logging.info("[TIMEANCHOR PATCH] Applied patched_replace_multimodal_special_tokens")
    
    Qwen2_5OmniProcessor.__call__ = patched_qwen2_5_omni_processor_call
    Logging.info("[TIMEANCHOR PATCH] Applied patched_qwen2_5_omni_processor_call")
    
    Qwen2_5OmniThinkerForConditionalGeneration.get_rope_index = patched_get_rope_index
    Logging.info("[TIMEANCHOR PATCH] Applied patched_get_rope_index")
    
    # Store the enable_time_anchors setting for runtime use
    # This will be passed through kwargs when calling processor
    Logging.info(f"[TIMEANCHOR PATCH] TimeAnchor enabled: {enable_time_anchors}")


def revert_timeanchor_patch() -> None:
    """Revert all TimeAnchor patches to original methods."""
    global _original_replace_multimodal_special_tokens
    global _original_qwen2_5_omni_processor_call
    global _original_get_rope_index
    
    if _original_replace_multimodal_special_tokens is not None:
        Qwen2_5OmniProcessor.replace_multimodal_special_tokens = _original_replace_multimodal_special_tokens
        Logging.info("[TIMEANCHOR PATCH] Reverted patched_replace_multimodal_special_tokens")
    
    if _original_qwen2_5_omni_processor_call is not None:
        Qwen2_5OmniProcessor.__call__ = _original_qwen2_5_omni_processor_call
        Logging.info("[TIMEANCHOR PATCH] Reverted patched_qwen2_5_omni_processor_call")
    
    if _original_get_rope_index is not None:
        Qwen2_5OmniThinkerForConditionalGeneration.get_rope_index = _original_get_rope_index
        Logging.info("[TIMEANCHOR PATCH] Reverted patched_get_rope_index")
