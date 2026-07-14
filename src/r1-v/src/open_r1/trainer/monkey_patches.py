"""
Monkey Patches for Qwen2.5-Omni Model

This module contains all monkey patches applied to Qwen2.5-Omni model components
to support TimeAnchor functionality for long video understanding.

Functions:
- patched_replace_multimodal_special_tokens: Extends replace_multimodal_special_tokens with TimeAnchor support
- patched_qwen2_5_omni_processor_call: Modified __call__ method with TimeAnchor and fps list support
- patched_get_rope_index: Modified get_rope_index to handle TimeAnchor position encoding
"""

import re
import math
import os
from typing import Optional

import numpy as np
import torch
from transformers import BatchFeature, Qwen2_5OmniProcessor
from transformers.models.qwen2_5_omni.processing_qwen2_5_omni import (
    Qwen2_5OmniProcessorKwargs,
)


def _debug_enabled() -> bool:
    """Return True when DEBUG_MODE is enabled (case-insensitive)."""
    v = str(os.getenv("DEBUG_MODE", "")).strip().lower()
    return v in {"1", "true", "yes", "y", "on"}


def _get_rank() -> int:
    """Best-effort rank getter; returns 0 when distributed is unavailable/uninitialized."""
    try:
        import torch.distributed as dist  # local import to avoid hard dep at import time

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
        "1",
        "true",
        "yes",
        "y",
        "on",
    }
    rank = _get_rank()
    if (not all_ranks) and rank != 0:
        return
    print(f"[OMNI_DEBUG][rank{rank}] {msg}")


def _processor_trace(msg: str) -> None:
    if str(os.getenv("OR_PROCESSOR_TRACE", "0")).strip().lower() not in {
        "1",
        "true",
        "yes",
        "y",
        "on",
    }:
        return
    rank = _get_rank()
    print(f"[PROCESSOR_TRACE] rank={rank} {msg}", flush=True)


def _find_token_from(tokens: list[int], token: int, start: int) -> int:
    try:
        return tokens.index(token, start)
    except ValueError:
        return len(tokens) + 1


# ============================================================================
# Patch 1: patched_replace_multimodal_special_tokens
# ============================================================================

# 保存原始方法的引用
_original_replace_multimodal_special_tokens = (
    Qwen2_5OmniProcessor.replace_multimodal_special_tokens
)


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
    video_durations=None,  # 每个视频的时长列表
):
    """
    扩展的 replace_multimodal_special_tokens 方法，支持 TimeAnchor 插入

    TimeAnchor 设计：
    - 在每个 2s chunk 的开始位置插入 <X.X seconds> 时间戳
    - 即使某个 chunk 没有视频帧（长视频稀疏采样），也生成对应的时间戳
    - 与 Qwen2.5-Omni 的音视频 chunk 机制完美对齐

    Args:
        enable_time_anchors: 是否启用 TimeAnchor 功能
        video_durations: 每个视频的时长列表，用于计算需要多少个 TimeAnchor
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
                    _log(
                        f"Video token length (no TimeAnchor, no audio): {video_seq_length}"
                    )
                else:
                    # 使用带音频的视频模式 + TimeAnchor
                    audio_token_indices = np.arange(next(audio_lengths))
                    curr_video_grid_thw = next(video_grid_thw)
                    height = curr_video_grid_thw[1] // self.video_processor.merge_size
                    width = curr_video_grid_thw[2] // self.video_processor.merge_size
                    video_token_indices = np.arange(curr_video_grid_thw[0]).reshape(
                        -1, 1, 1
                    )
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

                    # 获取当前视频的时长，计算需要多少个 TimeAnchor
                    video_duration = None
                    try:
                        video_duration = next(video_duration_iter)
                        total_time_chunks = max(
                            1, int(math.ceil(video_duration / seconds_per_chunk))
                        )
                        _log(
                            f"[DEBUG_TIMEANCHOR] video_duration: {video_duration}s, total_time_chunks from duration: {total_time_chunks}"
                        )
                    except StopIteration:
                        # 如果没有提供时长，根据 chunk 数量推断
                        total_time_chunks = max(
                            len(video_chunk_indexes), len(audio_chunk_indexes)
                        )
                        _log(
                            f"[DEBUG_TIMEANCHOR] No video_duration provided, using max(video_chunks, audio_chunks): {total_time_chunks}"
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
                        if (
                            skip_empty_chunks
                            and video_seq_length == 0
                            and audio_seq_length == 0
                        ):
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
                        self.vision_bos_token
                        + self.video_token
                        + self.vision_eos_token,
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

# 保存原始 __call__ 方法的引用
_original_qwen2_5_omni_processor_call = Qwen2_5OmniProcessor.__call__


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

    try:
        text_len = len(text) if isinstance(text, list) else 1
        audio_len = 0 if audio is None else len(audio) if isinstance(audio, list) else 1
        image_len = 0 if images is None else len(images) if isinstance(images, list) else 1
        video_len = 0 if videos is None else len(videos) if isinstance(videos, list) else 1
        _processor_trace(
            "enter "
            f"text={text_len} audio={audio_len} images={image_len} videos={video_len} "
            f"return_tensors={kwargs.get('return_tensors')}"
        )
    except Exception:
        _processor_trace("enter")

    # 提取 TimeAnchor 相关参数
    enable_time_anchors = kwargs.pop("enable_time_anchors", True)
    video_durations = kwargs.pop("video_durations", None)

    # Preserve list-valued fps for per-video timing logic, but pass a scalar
    # placeholder through HF typed-dict validation in _merge_kwargs().
    raw_fps = kwargs.get("fps")
    if isinstance(raw_fps, list):
        kwargs["fps"] = raw_fps[0] if raw_fps else None

    output_kwargs = self._merge_kwargs(
        Qwen2_5OmniProcessorKwargs,
        tokenizer_init_kwargs=self.tokenizer.init_kwargs,
        **kwargs,
    )
    _processor_trace("after_merge_kwargs")

    seconds_per_chunk = output_kwargs["videos_kwargs"].pop("seconds_per_chunk")
    position_id_per_seconds = output_kwargs["videos_kwargs"].pop(
        "position_id_per_seconds"
    )
    use_audio_in_video = output_kwargs["videos_kwargs"].pop("use_audio_in_video")

    if audio is not None:
        output_kwargs["audio_kwargs"]["padding"] = "max_length"
        _processor_trace("before_feature_extractor")
        audio_inputs = self.feature_extractor(audio, **output_kwargs["audio_kwargs"])
        _processor_trace("after_feature_extractor")
        audio_inputs["feature_attention_mask"] = audio_inputs.pop("attention_mask")
        audio_inputs["input_features"] = audio_inputs.pop("input_features")
        input_lengths = (audio_inputs["feature_attention_mask"].sum(-1) - 1) // 2 + 1
        audio_lengths = iter((input_lengths - 2) // 2 + 1)
        # 不要把 iterator 打成 list（会放大日志量）；仅在 debug 时打印摘要
        _log(f"Audio input lengths: {input_lengths.tolist()}")
        # 重置迭代器
        audio_lengths = iter((input_lengths - 2) // 2 + 1)
    else:
        audio_inputs = {}
        audio_lengths = iter([])

    if images is not None:
        _processor_trace("before_image_processor")
        images_inputs = self.image_processor(
            images=images, **output_kwargs["images_kwargs"]
        )
        _processor_trace("after_image_processor")
        image_grid_thw = iter(images_inputs["image_grid_thw"])
        _log(f"Image grid_thw: {images_inputs['image_grid_thw'].tolist()}")
    else:
        images_inputs = {}
        image_grid_thw = iter([])

    if videos is not None:
        # 检测并保持已 resize 的视频分辨率
        if (
            isinstance(videos, list)
            and len(videos) > 0
            and all(hasattr(video, "shape") for video in videos)
        ):
            # qwen_omni_utils has already sampled/resized these tensors. Disabling
            # resize here preserves mixed stage1/stage2 resolutions instead of
            # forcing every video to the first video's fast-stage size.
            output_kwargs["videos_kwargs"]["do_resize"] = False
            # print(
            #     f"[DEBUG_PROCESSOR] Video already resized to {h}x{w} ({actual_pixels} pixels), setting size to match"
            # )

        # print(f"[DEBUG_PROCESSOR] Before video_processor:")
        # print(f"[DEBUG_PROCESSOR]   videos type: {type(videos)}")
        # if isinstance(videos, list):
        #     for i, v in enumerate(videos):
        #         if hasattr(v, "shape"):
        #             print(f"[DEBUG_PROCESSOR]   videos[{i}] shape: {v.shape}")
        #         else:
        #             print(f"[DEBUG_PROCESSOR]   videos[{i}] type: {type(v)}")
        # print(
        #     f"[DEBUG_PROCESSOR]   output_kwargs['videos_kwargs']: {output_kwargs['videos_kwargs']}"
        # )

        _processor_trace("before_video_processor")
        videos_inputs = self.video_processor(
            videos=videos, **output_kwargs["videos_kwargs"]
        )
        _processor_trace("after_video_processor")

        # print(f"[DEBUG_PROCESSOR] After video_processor:")
        # print(f"[DEBUG_PROCESSOR]   videos_inputs keys: {videos_inputs.keys()}")
        # if "pixel_values_videos" in videos_inputs:
        #     print(
        #         f"[DEBUG_PROCESSOR]   pixel_values_videos shape: {videos_inputs['pixel_values_videos'].shape}"
        #     )

        fps = (
            raw_fps
            if raw_fps is not None
            else output_kwargs["videos_kwargs"].get("fps", 2.0)
        )
        video_grid_thw = videos_inputs["video_grid_thw"]

        # 支持 fps 为列表的情况
        if isinstance(fps, list):
            second_per_grid_ts = []
            for i in range(len(video_grid_thw)):
                current_fps = fps[i] if i < len(fps) else fps[-1]
                second_per_grid_ts.append(
                    self.video_processor.temporal_patch_size / current_fps
                )
        else:
            second_per_grid_ts = [self.video_processor.temporal_patch_size / fps] * len(
                video_grid_thw
            )
        videos_inputs["video_second_per_grid"] = second_per_grid_ts

        try:
            _log(
                f"Video grid_thw: {video_grid_thw.tolist()}, fps: {fps}, second_per_grid_ts: {second_per_grid_ts}"
            )
        except Exception:
            _log(
                f"Video grid_thw: {video_grid_thw}, fps: {fps}, second_per_grid_ts: {second_per_grid_ts}"
            )
        video_grid_thw = iter(video_grid_thw)
        video_second_per_grid = iter(second_per_grid_ts)
    else:
        videos_inputs = {}
        video_grid_thw = iter([])
        video_second_per_grid = iter([])

    if not isinstance(text, list):
        text = [text]

    if images is not None or videos is not None or audio is not None:
        _processor_trace("before_replace_multimodal_special_tokens")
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
        _processor_trace(
            "after_replace_multimodal_special_tokens "
            f"text_chars={sum(len(x) for x in text) if isinstance(text, list) else len(text)}"
        )

    _processor_trace("before_tokenizer")
    texts_inputs = self.tokenizer(text, **output_kwargs["text_kwargs"])
    _processor_trace("after_tokenizer")

    _processor_trace("exit")
    return BatchFeature(
        data={**texts_inputs, **images_inputs, **videos_inputs, **audio_inputs},
        tensor_type=kwargs.get("return_tensors"),
    )


# ============================================================================
# Patch 3: patched_get_rope_index
# ============================================================================

from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import (
    Qwen2_5OmniThinkerForConditionalGeneration,
)

# 保存原始方法的引用
_original_get_rope_index = Qwen2_5OmniThinkerForConditionalGeneration.get_rope_index


def patched_get_rope_index(
    self,
    input_ids: torch.LongTensor,
    image_grid_thw=None,
    video_grid_thw=None,
    attention_mask=None,
    use_audio_in_video: bool = False,
    audio_seqlens=None,
    second_per_grids=None,
):
    """
    修改后的 get_rope_index 方法，支持 TimeAnchor tokens

    TimeAnchor 是普通文本 tokens，格式如 <0 seconds>, <2 seconds> 等
    被插入到每个 audio/video chunk 之前，用于标记时间信息

    关键修改：
    1. 在 use_audio_in_video=True 分支中，正确处理 TimeAnchor tokens
    2. 通过分析 input_ids 中 video_token 和 audio_token 的实际位置来推断 TimeAnchor 的位置
    3. 为 TimeAnchors 分配线性递增的位置编码（与普通文本相同）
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
    if input_ids is not None and (
        image_grid_thw is not None or video_grid_thw is not None
    ):
        total_input_ids = input_ids
        if attention_mask is not None:
            attention_mask = attention_mask == 1
        position_ids = torch.ones(
            3,
            input_ids.shape[0],
            input_ids.shape[1],
            dtype=input_ids.dtype,
            device=input_ids.device,
        )
        image_idx, video_idx, audio_idx = 0, 0, 0
        for i, input_ids in enumerate(total_input_ids):
            if attention_mask is not None:
                input_ids = input_ids[attention_mask[i]]
            image_nums, video_nums, audio_nums = 0, 0, 0
            vision_start_indices = torch.argwhere(
                input_ids == vision_start_token_id
            ).squeeze(1)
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
            remain_images, remain_videos, remain_audios = (
                image_nums,
                video_nums,
                audio_nums,
            )
            multimodal_nums = (
                image_nums + audio_nums
                if use_audio_in_video
                else image_nums + video_nums + audio_nums
            )
            for _ in range(multimodal_nums):
                st_idx = (
                    llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                )
                not_found = len(input_tokens) + 1
                ed_image = (
                    _find_token_from(input_tokens, image_token_id, st)
                    if remain_images > 0
                    else not_found
                )
                ed_video = (
                    _find_token_from(input_tokens, video_token_id, st)
                    if remain_videos > 0
                    else not_found
                )
                ed_audio = (
                    _find_token_from(input_tokens, audio_token_id, st)
                    if remain_audios > 0
                    else not_found
                )
                min_ed = min(ed_image, ed_video, ed_audio)
                if min_ed == not_found:
                    _log(
                        "No remaining multimodal placeholder found from "
                        f"st={st}; breaking RoPE multimodal scan"
                    )
                    break

                # 独立音频处理（无 TimeAnchor 情况）
                if min_ed == ed_audio and (
                    not use_audio_in_video or min_ed != ed_video
                ):
                    text_len = min_ed - st - 1
                    if text_len > 0:
                        st_idx = (
                            llm_pos_ids_list[-1].max() + 1
                            if len(llm_pos_ids_list) > 0
                            else 0
                        )
                        llm_pos_ids_list.append(
                            torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx
                        )
                    elif text_len < 0:
                        print(
                            f"[WARNING] text_len={text_len} < 0 in audio branch, st={st}, min_ed={min_ed}"
                        )
                        continue

                    st_idx = (
                        llm_pos_ids_list[-1].max() + 1
                        if len(llm_pos_ids_list) > 0
                        else 0
                    )
                    bos_len = 1
                    llm_pos_ids_list.append(
                        torch.arange(bos_len).view(1, -1).expand(3, -1) + st_idx
                    )

                    st_idx = (
                        llm_pos_ids_list[-1].max() + 1
                        if len(llm_pos_ids_list) > 0
                        else 0
                    )
                    audio_len = ((audio_seqlens[audio_idx] - 1) // 2 + 1 - 2) // 2 + 1
                    llm_pos_ids = (
                        torch.arange(audio_len).view(1, -1).expand(3, -1) + st_idx
                    )
                    llm_pos_ids_list.append(llm_pos_ids)

                    st_idx = (
                        llm_pos_ids_list[-1].max() + 1
                        if len(llm_pos_ids_list) > 0
                        else 0
                    )
                    eos_len = 1
                    llm_pos_ids_list.append(
                        torch.arange(eos_len).view(1, -1).expand(3, -1) + st_idx
                    )

                    st += text_len + bos_len + audio_len + eos_len
                    audio_idx += 1
                    remain_audios -= 1

                elif min_ed == ed_image:
                    text_len = min_ed - st - 1
                    if text_len > 0:
                        st_idx = (
                            llm_pos_ids_list[-1].max() + 1
                            if len(llm_pos_ids_list) > 0
                            else 0
                        )
                        llm_pos_ids_list.append(
                            torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx
                        )
                    elif text_len < 0:
                        print(
                            f"[WARNING] text_len={text_len} < 0 in image branch, st={st}, min_ed={min_ed}"
                        )
                        continue

                    st_idx = (
                        llm_pos_ids_list[-1].max() + 1
                        if len(llm_pos_ids_list) > 0
                        else 0
                    )
                    bos_len = 1
                    llm_pos_ids_list.append(
                        torch.arange(bos_len).view(1, -1).expand(3, -1) + st_idx
                    )

                    st_idx = (
                        llm_pos_ids_list[-1].max() + 1
                        if len(llm_pos_ids_list) > 0
                        else 0
                    )
                    grid_t = image_grid_thw[image_idx][0]
                    grid_hs = image_grid_thw[:, 1]
                    grid_ws = image_grid_thw[:, 2]
                    t_index = (
                        torch.arange(grid_t) * 1 * position_id_per_seconds
                    ).long()
                    llm_pos_ids = self.get_llm_pos_ids_for_vision(
                        st_idx, image_idx, spatial_merge_size, t_index, grid_hs, grid_ws
                    )
                    image_len = image_grid_thw[image_idx].prod() // (
                        spatial_merge_size**2
                    )
                    llm_pos_ids_list.append(llm_pos_ids)

                    st_idx = (
                        llm_pos_ids_list[-1].max() + 1
                        if len(llm_pos_ids_list) > 0
                        else 0
                    )
                    eos_len = 1
                    llm_pos_ids_list.append(
                        torch.arange(eos_len).view(1, -1).expand(3, -1) + st_idx
                    )

                    st += text_len + bos_len + image_len + eos_len
                    image_idx += 1
                    remain_images -= 1

                elif min_ed == ed_video and not use_audio_in_video:
                    text_len = min_ed - st - 1
                    if text_len > 0:
                        st_idx = (
                            llm_pos_ids_list[-1].max() + 1
                            if len(llm_pos_ids_list) > 0
                            else 0
                        )
                        llm_pos_ids_list.append(
                            torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx
                        )
                    elif text_len < 0:
                        print(
                            f"[WARNING] text_len={text_len} < 0 in video branch, st={st}, min_ed={min_ed}"
                        )
                        continue

                    st_idx = (
                        llm_pos_ids_list[-1].max() + 1
                        if len(llm_pos_ids_list) > 0
                        else 0
                    )
                    bos_len = 1
                    llm_pos_ids_list.append(
                        torch.arange(bos_len).view(1, -1).expand(3, -1) + st_idx
                    )

                    st_idx = (
                        llm_pos_ids_list[-1].max() + 1
                        if len(llm_pos_ids_list) > 0
                        else 0
                    )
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
                    video_len = video_grid_thw[video_idx].prod() // (
                        spatial_merge_size**2
                    )
                    llm_pos_ids_list.append(llm_pos_ids)

                    st_idx = (
                        llm_pos_ids_list[-1].max() + 1
                        if len(llm_pos_ids_list) > 0
                        else 0
                    )
                    eos_len = 1
                    llm_pos_ids_list.append(
                        torch.arange(eos_len).view(1, -1).expand(3, -1) + st_idx
                    )

                    st += text_len + bos_len + video_len + eos_len
                    video_idx += 1
                    remain_videos -= 1

                elif min_ed == ed_video and use_audio_in_video:
                    # 支持 TimeAnchor 的处理分支
                    audio_len = ((audio_seqlens[audio_idx] - 1) // 2 + 1 - 2) // 2 + 1
                    grid_t = video_grid_thw[video_idx][0]
                    grid_hs = video_grid_thw[:, 1]
                    grid_ws = video_grid_thw[:, 2]
                    video_len = video_grid_thw[video_idx].prod() // (
                        spatial_merge_size**2
                    )

                    # 找到 vision_bos 的位置
                    vision_bos_pos = None
                    for idx in range(st, min(st + 200, len(input_tokens))):
                        if input_tokens[idx] == vision_start_token_id:
                            vision_bos_pos = idx
                            break

                    has_bos_pair = vision_bos_pos is not None
                    if has_bos_pair:
                        text_len = vision_bos_pos - st
                        current_pos = vision_bos_pos + 2
                    else:
                        # We may re-enter a media block when the estimated audio/video
                        # placeholder lengths do not consume the whole block. In that
                        # case there is no real vision_bos/audio_bos at `st`, so do not
                        # synthesize two extra position ids for non-existent tokens.
                        text_len = min_ed - st
                        current_pos = min_ed

                    # 为 vision_bos 之前的文本分配位置编码
                    if text_len > 0:
                        st_idx = (
                            llm_pos_ids_list[-1].max() + 1
                            if len(llm_pos_ids_list) > 0
                            else 0
                        )
                        llm_pos_ids_list.append(
                            torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx
                        )
                    elif text_len < 0:
                        print(
                            f"[WARNING patched_get_rope_index] text_len={text_len} < 0, st={st}, min_ed={min_ed}"
                        )
                        text_len = 0

                    # 为真实存在的 vision_bos 和 audio_bos 分配位置编码
                    if has_bos_pair:
                        st_idx = (
                            llm_pos_ids_list[-1].max() + 1
                            if len(llm_pos_ids_list) > 0
                            else 0
                        )
                        bos_len = 1
                        llm_pos_ids_list.append(
                            torch.arange(bos_len).view(1, -1).expand(3, -1) + st_idx
                        )
                        llm_pos_ids_list.append(
                            torch.arange(bos_len).view(1, -1).expand(3, -1) + st_idx
                        )

                    # 计算 audio 和 video 的时间相关位置编码
                    st_idx = (
                        llm_pos_ids_list[-1].max() + 1
                        if len(llm_pos_ids_list) > 0
                        else 0
                    )
                    audio_llm_pos_ids = (
                        torch.arange(audio_len).view(1, -1).expand(3, -1) + st_idx
                    )

                    t_index = (
                        torch.arange(grid_t)
                        * second_per_grids[video_idx].cpu().float()
                        * position_id_per_seconds
                    ).long()
                    video_llm_pos_ids = self.get_llm_pos_ids_for_vision(
                        st_idx, video_idx, spatial_merge_size, t_index, grid_hs, grid_ws
                    )

                    # 计算 chunk 索引
                    t_ntoken_per_chunk = int(
                        position_id_per_seconds * seconds_per_chunk
                    )
                    video_chunk_indexes = self.get_chunked_index(
                        video_llm_pos_ids[0], t_ntoken_per_chunk, st_idx
                    )
                    audio_chunk_indexes = self.get_chunked_index(
                        audio_llm_pos_ids[0], t_ntoken_per_chunk, st_idx
                    )

                    # 直接遍历 token 序列，按 token 类型分配位置编码
                    video_pos_idx = 0
                    audio_pos_idx = 0

                    audio_token_positions = [
                        idx
                        for idx, tok in enumerate(input_tokens)
                        if tok == audio_token_id
                    ]
                    audio_positions_after_bos = [
                        p for p in audio_token_positions if p >= current_pos
                    ]

                    if len(audio_positions_after_bos) >= audio_len:
                        last_audio_pos = audio_positions_after_bos[audio_len - 1]
                        region_end = last_audio_pos + 3
                    else:
                        region_end = current_pos + video_len + audio_len + 2

                    inner_start = current_pos
                    inner_end = region_end - 2

                    # 收集连续的 TimeAnchor tokens
                    time_anchor_tokens = []
                    pos = inner_start

                    while pos < inner_end:
                        tok = input_tokens[pos]

                        if tok == video_token_id:
                            # 先处理之前累积的 TimeAnchor tokens
                            if time_anchor_tokens:
                                tm_len = len(time_anchor_tokens)
                                st_idx = (
                                    llm_pos_ids_list[-1].max() + 1
                                    if len(llm_pos_ids_list) > 0
                                    else 0
                                )
                                llm_pos_ids_list.append(
                                    torch.arange(tm_len).view(1, -1).expand(3, -1)
                                    + st_idx
                                )
                                time_anchor_tokens = []

                            # 为 video token 分配位置编码
                            if video_pos_idx < video_len:
                                llm_pos_ids_list.append(
                                    video_llm_pos_ids[
                                        :, video_pos_idx : video_pos_idx + 1
                                    ]
                                )
                                video_pos_idx += 1
                            else:
                                st_idx = (
                                    llm_pos_ids_list[-1].max() + 1
                                    if len(llm_pos_ids_list) > 0
                                    else 0
                                )
                                llm_pos_ids_list.append(
                                    torch.arange(1).view(1, -1).expand(3, -1) + st_idx
                                )
                            pos += 1

                        elif tok == audio_token_id:
                            # 先处理之前累积的 TimeAnchor tokens
                            if time_anchor_tokens:
                                tm_len = len(time_anchor_tokens)
                                st_idx = (
                                    llm_pos_ids_list[-1].max() + 1
                                    if len(llm_pos_ids_list) > 0
                                    else 0
                                )
                                llm_pos_ids_list.append(
                                    torch.arange(tm_len).view(1, -1).expand(3, -1)
                                    + st_idx
                                )
                                time_anchor_tokens = []

                            # 为 audio token 分配位置编码
                            if audio_pos_idx < audio_len:
                                llm_pos_ids_list.append(
                                    audio_llm_pos_ids[
                                        :, audio_pos_idx : audio_pos_idx + 1
                                    ]
                                )
                                audio_pos_idx += 1
                            else:
                                st_idx = (
                                    llm_pos_ids_list[-1].max() + 1
                                    if len(llm_pos_ids_list) > 0
                                    else 0
                                )
                                llm_pos_ids_list.append(
                                    torch.arange(1).view(1, -1).expand(3, -1) + st_idx
                                )
                            pos += 1

                        else:
                            # TimeAnchor 或其他文本 token
                            time_anchor_tokens.append(tok)
                            pos += 1

                    # 处理最后可能剩余的 TimeAnchor tokens
                    if time_anchor_tokens:
                        tm_len = len(time_anchor_tokens)
                        st_idx = (
                            llm_pos_ids_list[-1].max() + 1
                            if len(llm_pos_ids_list) > 0
                            else 0
                        )
                        llm_pos_ids_list.append(
                            torch.arange(tm_len).view(1, -1).expand(3, -1) + st_idx
                        )

                    # 为 audio_eos 和 vision_eos 分配位置编码
                    st_idx = (
                        llm_pos_ids_list[-1].max() + 1
                        if len(llm_pos_ids_list) > 0
                        else 0
                    )
                    eos_len = 1
                    llm_pos_ids_list.append(
                        torch.arange(eos_len).view(1, -1).expand(3, -1) + st_idx
                    )
                    llm_pos_ids_list.append(
                        torch.arange(eos_len).view(1, -1).expand(3, -1) + st_idx
                    )

                    old_st = st
                    st = region_end

                    audio_idx += 1
                    video_idx += 1
                    remain_videos -= 1
                    remain_audios -= 1

            # 处理剩余的文本
            if st < len(input_tokens):
                st_idx = (
                    llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                )
                text_len = len(input_tokens) - st
                if text_len > 0:
                    llm_pos_ids_list.append(
                        torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx
                    )

            llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
            expected_len = (
                int(attention_mask[i].sum().item())
                if attention_mask is not None
                else int(input_ids.shape[0])
            )
            actual_len = int(llm_positions.shape[1])
            if actual_len != expected_len:
                print(
                    "[WARNING patched_get_rope_index] "
                    f"position length mismatch, actual={actual_len}, expected={expected_len}; "
                    "applying length reconciliation",
                    flush=True,
                )
                if actual_len > expected_len:
                    llm_positions = llm_positions[:, :expected_len]
                else:
                    st_idx = (
                        llm_positions.max() + 1
                        if llm_positions.numel() > 0
                        else 0
                    )
                    pad_len = expected_len - actual_len
                    pad_positions = (
                        torch.arange(pad_len).view(1, -1).expand(3, -1) + st_idx
                    )
                    llm_positions = torch.cat([llm_positions, pad_positions], dim=1)

            if attention_mask is not None:
                position_ids[..., i, attention_mask[i]] = llm_positions.to(
                    position_ids.device
                )
            else:
                position_ids[..., i, :] = llm_positions.to(position_ids.device)
            mrope_position_deltas.append(llm_positions.max() + 1 - len(input_ids))
        mrope_position_deltas = (
            torch.tensor(mrope_position_deltas).unsqueeze(1).to(device=input_ids.device)
        )

        return position_ids, mrope_position_deltas
    else:
        position_ids = attention_mask.long().cumsum(-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 1)
        position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)
        max_position_ids = position_ids.max(0, keepdim=False)[0].max(-1, keepdim=True)[
            0
        ]
        mrope_position_deltas = max_position_ids + 1 - attention_mask.shape[-1]
        return position_ids, mrope_position_deltas


# ============================================================================
# Apply All Patches
# ============================================================================


def apply_all_patches():
    """Apply all monkey patches to Qwen2.5-Omni model components."""
    # Patch 1: replace_multimodal_special_tokens
    Qwen2_5OmniProcessor.replace_multimodal_special_tokens = (
        patched_replace_multimodal_special_tokens
    )
    print("[MONKEY PATCH] Applied patched_replace_multimodal_special_tokens")

    # Patch 2: __call__
    Qwen2_5OmniProcessor.__call__ = patched_qwen2_5_omni_processor_call
    print("[MONKEY PATCH] Applied patched_qwen2_5_omni_processor_call")

    # Patch 3: get_rope_index
    Qwen2_5OmniThinkerForConditionalGeneration.get_rope_index = patched_get_rope_index
    print("[MONKEY PATCH] Applied patched_get_rope_index for TimeAnchor support")


def revert_all_patches():
    """Revert all monkey patches to original methods."""
    # Revert Patch 1
    Qwen2_5OmniProcessor.replace_multimodal_special_tokens = (
        _original_replace_multimodal_special_tokens
    )
    print("[MONKEY PATCH] Reverted patched_replace_multimodal_special_tokens")

    # Revert Patch 2
    Qwen2_5OmniProcessor.__call__ = _original_qwen2_5_omni_processor_call
    print("[MONKEY PATCH] Reverted patched_qwen2_5_omni_processor_call")

    # Revert Patch 3
    Qwen2_5OmniThinkerForConditionalGeneration.get_rope_index = _original_get_rope_index
    print("[MONKEY PATCH] Reverted patched_get_rope_index")
