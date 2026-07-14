"""
用途: 让 Qwen2.5-Omni 训练输入直接复用 raw processor 语义

主要逻辑:
- 直接调用底层 `Qwen2_5OmniProcessor.__call__`
- 复用 raw processor 的 multimodal token 展开与 `use_audio_in_video` 语义
- 在 raw input_ids 之上重建 SFT labels，并输出 DEBUG_MODE 下的 token 统计

输入:
- images: 图像列表
- hf_messages: HuggingFace conversation 格式消息
- audios: 音频数组列表
- videos: 视频帧列表

输出:
- input_ids: 单样本 token 序列
- labels: 与 raw processor 对齐的 SFT labels
- 其余 multimodal tensors: 直接复用 raw processor 返回
"""

import os
from typing import List, Optional

import numpy as np
import torch
from PIL.Image import Image
from loguru import logger
from transformers import Qwen2_5OmniProcessor
from transformers.models.qwen2_5_omni.processing_qwen2_5_omni import (
    Qwen2_5OmniProcessorKwargs,
)

from lmms_engine.mapping_func import register_processor

from .base_qwen2_5_processor import BaseQwen2_5_DataProcessor


def _debug_enabled() -> bool:
    value = str(os.getenv("DEBUG_MODE", "")).strip().lower()
    return value in {"1", "true", "yes", "y", "on"}


@register_processor("Qwen2_5OmniProcessor")
class Qwen2_5OmniDataProcessor(BaseQwen2_5_DataProcessor):
    def _build_processor(self):
        model_path = getattr(self.config, "processor_path", self.config.processor_name)
        processor = Qwen2_5OmniProcessor.from_pretrained(model_path, trust_remote_code=True, local_files_only=False)

        image_max_pixels = self.config.extra_kwargs.get("image_max_pixels", None)
        image_min_pixels = self.config.extra_kwargs.get("image_min_pixels", None)
        if image_max_pixels:
            processor.image_processor.max_pixels = image_max_pixels
        if image_min_pixels:
            processor.image_processor.min_pixels = image_min_pixels

        video_max_pixels = self.config.extra_kwargs.get("video_max_pixels", None)
        video_min_pixels = self.config.extra_kwargs.get("video_min_pixels", None)
        if video_max_pixels:
            processor.video_processor.max_pixels = video_max_pixels
        if video_min_pixels:
            processor.video_processor.min_pixels = video_min_pixels

        audio_max_length = self.config.extra_kwargs.get("audio_max_length", None)
        if audio_max_length and hasattr(processor, "audio_processor"):
            processor.audio_processor.max_length = audio_max_length

        if audio_max_length is not None:
            processor.audio_max_length = audio_max_length

        return processor

    def build(self):
        self.processor = self._build_processor()
        self._default_system_prefix = self.processor.apply_chat_template(
            [{"role": "system", "content": [{"type": "text", "text": "You are a helpful assistant."}]}],
            tokenize=False,
            add_generation_prompt=False,
        )

    @property
    def audio_processor(self):
        return self.processor.feature_extractor

    @property
    def audio_token_id(self):
        if hasattr(self.processor, "audio_token_id"):
            return self.processor.audio_token_id
        if hasattr(self.tokenizer, "audio_token_id"):
            return self.tokenizer.audio_token_id
        if hasattr(self.processor, "audio_token") and self.processor.audio_token:
            return self.tokenizer.convert_tokens_to_ids(self.processor.audio_token)
        return None

    @property
    def image_token_id(self):
        image_token = getattr(self.processor, "image_token", None)
        if image_token is None:
            return None
        return self.tokenizer.convert_tokens_to_ids(image_token)

    @property
    def video_token_id(self):
        video_token = getattr(self.processor, "video_token", None)
        if video_token is None:
            return None
        return self.tokenizer.convert_tokens_to_ids(video_token)

    @property
    def tokenizer(self):
        return self.processor.tokenizer

    @property
    def sampling_rate(self):
        return self.processor.feature_extractor.sampling_rate

    def _merge_output_kwargs(self, **kwargs):
        if hasattr(self.processor, "_merge_kwargs"):
            return self.processor._merge_kwargs(
                Qwen2_5OmniProcessorKwargs,
                tokenizer_init_kwargs=self.tokenizer.init_kwargs,
                **kwargs,
            )
        return kwargs

    def _ensure_list(self, value):
        if value is None:
            return []
        if isinstance(value, torch.Tensor):
            if value.ndim == 0:
                return [value.item()]
            return [item for item in value]
        if isinstance(value, np.ndarray):
            return [item for item in value]
        if isinstance(value, list):
            return value
        if isinstance(value, tuple):
            return list(value)
        return [value]

    def _replace_multimodal_special_tokens(
        self,
        rendered_text: str,
        audio_lengths,
        image_grid_thw,
        video_grid_thw,
        video_second_per_grid,
        use_audio_in_video: bool,
        enable_time_anchors: bool,
        video_durations,
        merged_kwargs,
    ) -> str:
        audio_lengths = [int(x.item()) if isinstance(x, torch.Tensor) else int(x) for x in self._ensure_list(audio_lengths)]
        image_grid_thw = [torch.as_tensor(x) for x in self._ensure_list(image_grid_thw)]
        video_grid_thw = [torch.as_tensor(x) for x in self._ensure_list(video_grid_thw)]
        video_second_per_grid = [
            float(x.item()) if isinstance(x, torch.Tensor) else float(x) for x in self._ensure_list(video_second_per_grid)
        ]
        position_id_per_seconds = merged_kwargs.get("videos_kwargs", {}).get(
            "position_id_per_seconds",
            getattr(getattr(self.processor, "video_processor", None), "position_id_per_seconds", 25),
        )
        seconds_per_chunk = merged_kwargs.get("videos_kwargs", {}).get(
            "seconds_per_chunk",
            getattr(self.processor, "seconds_per_chunk", 2.0),
        )

        try:
            processed = self.processor.replace_multimodal_special_tokens(
                [rendered_text],
                iter(audio_lengths),
                iter(image_grid_thw),
                iter(video_grid_thw),
                video_second_per_grid=iter(video_second_per_grid),
                use_audio_in_video=use_audio_in_video,
                position_id_per_seconds=position_id_per_seconds,
                seconds_per_chunk=seconds_per_chunk,
                enable_time_anchors=enable_time_anchors,
                video_durations=video_durations,
            )
        except TypeError:
            processed = self.processor.replace_multimodal_special_tokens(
                [rendered_text],
                iter(audio_lengths),
                iter(image_grid_thw),
                iter(video_grid_thw),
                iter(video_second_per_grid),
                use_audio_in_video,
                position_id_per_seconds,
                seconds_per_chunk,
            )
        return processed[0]

    def _message_modality_counts(self, message, use_audio_in_video: bool, video_has_audio: List[bool], video_has_audio_idx: int):
        image_count = 0
        video_count = 0
        audio_count = 0
        video_durations_count = 0
        for content in message["content"]:
            content_type = content.get("type")
            if content_type in {"image", "image_url"}:
                image_count += 1
            elif content_type in {"audio", "audio_url"}:
                audio_count += 1
            elif content_type in {"video", "video_url"}:
                video_count += 1
                video_durations_count += 1
                has_audio = False
                if video_has_audio_idx < len(video_has_audio):
                    has_audio = bool(video_has_audio[video_has_audio_idx])
                if use_audio_in_video and has_audio:
                    audio_count += 1
                video_has_audio_idx += 1
        return image_count, audio_count, video_count, video_durations_count, video_has_audio_idx

    def _render_single_message(self, message) -> str:
        rendered = self.processor.apply_chat_template([message], tokenize=False, add_generation_prompt=False)
        if message.get("role") != "system" and rendered.startswith(self._default_system_prefix):
            rendered = rendered[len(self._default_system_prefix) :]
        return rendered

    def _build_labels(
        self,
        hf_messages,
        full_input_ids: torch.Tensor,
        outputs,
        merged_kwargs,
        use_audio_in_video: bool,
        enable_time_anchors: bool,
        video_durations,
        video_has_audio,
        add_system_prompt: bool,
        add_generation_prompt: bool,
        system_message: str,
    ) -> torch.Tensor:
        messages_for_labels = list(hf_messages)
        if add_system_prompt and messages_for_labels and messages_for_labels[0]["role"] != "system":
            messages_for_labels = [{"role": "system", "content": [{"type": "text", "text": system_message}]}] + messages_for_labels

        image_grid_thw = self._ensure_list(outputs.get("image_grid_thw"))
        video_grid_thw = self._ensure_list(outputs.get("video_grid_thw"))
        video_second_per_grid = self._ensure_list(outputs.get("video_second_per_grid"))
        audio_feature_lengths = outputs.get("audio_feature_lengths")
        if audio_feature_lengths is None and outputs.get("feature_attention_mask") is not None:
            audio_feature_lengths = (outputs["feature_attention_mask"].sum(-1) - 1) // 2 + 1
        audio_feature_lengths = self._ensure_list(audio_feature_lengths)
        audio_token_lengths = [max((int(x) - 2) // 2 + 1, 0) for x in audio_feature_lengths]
        video_durations = [] if video_durations is None else list(video_durations)
        video_has_audio = [] if video_has_audio is None else list(video_has_audio)

        text_kwargs = dict(merged_kwargs.get("text_kwargs", {}))
        text_kwargs.pop("return_tensors", None)

        labels: List[int] = []
        rebuilt_ids: List[int] = []
        image_idx = 0
        audio_idx = 0
        video_idx = 0
        duration_idx = 0
        video_has_audio_idx = 0

        for message in messages_for_labels:
            rendered = self._render_single_message(message)
            image_count, audio_count, video_count, duration_count, video_has_audio_idx = self._message_modality_counts(
                message,
                use_audio_in_video,
                video_has_audio,
                video_has_audio_idx,
            )

            processed_text = self._replace_multimodal_special_tokens(
                rendered,
                audio_token_lengths[audio_idx : audio_idx + audio_count],
                image_grid_thw[image_idx : image_idx + image_count],
                video_grid_thw[video_idx : video_idx + video_count],
                video_second_per_grid[video_idx : video_idx + video_count],
                use_audio_in_video=use_audio_in_video,
                enable_time_anchors=enable_time_anchors,
                video_durations=video_durations[duration_idx : duration_idx + duration_count],
                merged_kwargs=merged_kwargs,
            )
            message_ids = self.tokenizer(processed_text, **text_kwargs)["input_ids"]
            if message_ids and isinstance(message_ids[0], list):
                message_ids = message_ids[0]

            rebuilt_ids.extend(message_ids)
            if message["role"] in {"user", "system"}:
                labels.extend([-100] * len(message_ids))
            else:
                message_labels = list(message_ids)
                for idx in range(min(3, len(message_labels))):
                    message_labels[idx] = -100
                labels.extend(message_labels)

            image_idx += image_count
            audio_idx += audio_count
            video_idx += video_count
            duration_idx += duration_count

        if add_generation_prompt:
            generation_tokens = self.tokenizer.encode("<|im_start|>assistant\n")
            rebuilt_ids.extend(generation_tokens)
            labels.extend([-100] * len(generation_tokens))

        rebuilt_tensor = torch.tensor(rebuilt_ids, dtype=torch.long)
        if not torch.equal(rebuilt_tensor, full_input_ids):
            raise ValueError(
                "Raw processor label reconstruction mismatch: "
                f"rebuilt_len={rebuilt_tensor.shape[0]}, full_len={full_input_ids.shape[0]}"
            )

        labels_tensor = torch.tensor(labels, dtype=torch.long)
        for token_id in [self.image_token_id, self.audio_token_id, self.video_token_id]:
            if token_id is not None:
                labels_tensor[full_input_ids == token_id] = -100
        return labels_tensor

    def _debug_token_stats(
        self,
        outputs,
        audios,
        videos,
        debug_sample_id,
        debug_video_paths,
    ):
        if not _debug_enabled():
            return

        input_ids = outputs["input_ids"]
        labels = outputs["labels"]
        audio_tokens = 0
        video_tokens = 0
        if self.audio_token_id is not None:
            audio_tokens = int((input_ids == self.audio_token_id).sum().item())
        if self.video_token_id is not None:
            video_tokens = int((input_ids == self.video_token_id).sum().item())

        logger.info(
            "Qwen2.5-Omni sample stats: sample_id={}, total_tokens={}, trainable_tokens={}, "
            "audio_tokens={}, video_tokens={}, num_audio_items={}, num_video_items={}, video_paths={}",
            debug_sample_id,
            int(input_ids.shape[0]),
            int((labels != -100).sum().item()),
            audio_tokens,
            video_tokens,
            0 if audios is None else len(audios),
            0 if videos is None else len(videos),
            debug_video_paths,
        )
        if "audio_feature_lengths" in outputs:
            logger.info("Qwen2.5-Omni audio_feature_lengths={}", outputs["audio_feature_lengths"].tolist())
        if "video_grid_thw" in outputs:
            try:
                logger.info("Qwen2.5-Omni video_grid_thw={}", outputs["video_grid_thw"].tolist())
            except Exception:
                logger.info("Qwen2.5-Omni video_grid_thw={}", outputs["video_grid_thw"])
        if "video_second_per_grid" in outputs:
            try:
                logger.info("Qwen2.5-Omni video_second_per_grid={}", outputs["video_second_per_grid"].tolist())
            except Exception:
                logger.info("Qwen2.5-Omni video_second_per_grid={}", outputs["video_second_per_grid"])

    def process(
        self,
        images: List[Image],
        hf_messages,
        audios: Optional[List[np.ndarray]] = None,
        sampling_rate: Optional[int] = None,
        videos=None,
        system_message: str = "You are a helpful assistant",
        add_system_prompt=True,
        add_generation_prompt=False,
        **kwargs,
    ):
        processor_kwargs = dict(kwargs)
        video_has_audio = processor_kwargs.pop("video_has_audio", None)
        debug_sample_id = processor_kwargs.pop("debug_sample_id", None)
        debug_video_paths = processor_kwargs.pop("debug_video_paths", None)
        video_durations = processor_kwargs.get("video_durations")
        enable_time_anchors = bool(processor_kwargs.get("enable_time_anchors", True))
        use_audio_in_video = bool(processor_kwargs.get("use_audio_in_video", False))
        if sampling_rate is not None:
            processor_kwargs.setdefault("sampling_rate", sampling_rate)

        messages_for_processing = list(hf_messages)
        if add_system_prompt and messages_for_processing and messages_for_processing[0]["role"] != "system":
            messages_for_processing = [{"role": "system", "content": [{"type": "text", "text": system_message}]}] + messages_for_processing

        merged_kwargs = self._merge_output_kwargs(**processor_kwargs)
        text = self.processor.apply_chat_template(
            messages_for_processing,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
        outputs = dict(
            self.processor(
                text=text,
                images=images,
                videos=videos,
                audio=audios,
                return_tensors="pt",
                **processor_kwargs,
            )
        )

        input_ids = outputs["input_ids"]
        if input_ids.dim() == 2 and input_ids.shape[0] == 1:
            input_ids = input_ids.squeeze(0)
        outputs["input_ids"] = input_ids
        outputs.pop("attention_mask", None)
        outputs["use_audio_in_video"] = use_audio_in_video
        if debug_sample_id is not None:
            outputs["debug_sample_id"] = str(debug_sample_id)

        if "feature_attention_mask" in outputs and "audio_feature_lengths" not in outputs:
            outputs["audio_feature_lengths"] = (outputs["feature_attention_mask"].sum(-1) - 1) // 2 + 1

        outputs["labels"] = self._build_labels(
            hf_messages=messages_for_processing,
            full_input_ids=outputs["input_ids"],
            outputs=outputs,
            merged_kwargs=merged_kwargs,
            use_audio_in_video=use_audio_in_video,
            enable_time_anchors=enable_time_anchors,
            video_durations=video_durations,
            video_has_audio=video_has_audio,
            add_system_prompt=False,
            add_generation_prompt=add_generation_prompt,
            system_message=system_message,
        )

        self._debug_token_stats(
            outputs=outputs,
            audios=audios,
            videos=videos,
            debug_sample_id=debug_sample_id,
            debug_video_paths=debug_video_paths,
        )
        return outputs
