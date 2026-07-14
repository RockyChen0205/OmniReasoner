"""
用途: Cold-start SFT 两阶段视频数据集（支持全局+局部裁剪视频输入）

主要逻辑:
- 继承 QwenOmniIterableDataset
- 支持两阶段视频输入：全局视频（Stage1）+ 局部裁剪视频（Stage2）
- 通过 video_start/video_end 参数实现视频片段裁剪
- 使用 qwen_omni_utils 加载视频时传递裁剪参数

输入:
- JSONL 数据，每条记录包含 5 轮对话（system, user1, assistant1, user2, assistant2）
- 或 3 轮对话（stage1_mode=answer 的样本）

输出:
- 模型输入 tensor dict，包含 input_ids, attention_mask, labels 等
"""

from __future__ import annotations

import os
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from datasets import Dataset as HFDataset
from loguru import logger

from lmms_engine.datasets.collator import VisionCollator
from lmms_engine.datasets.iterable.multimodal_iterable_dataset import (
    MultiModalIterableDataset,
)
from lmms_engine.mapping_func import register_dataset
from lmms_engine.utils.train_utils import TrainUtilities
from .coldstart_two_stage_constants import (
    StageVideoParams,
    STAGE2_AUDIO_MAX_SEC,
    STAGE2_SHORT_THRESHOLD_SEC,
    resolve_two_stage_video_profile,
)

try:
    from qwen_omni_utils import process_mm_info
except ImportError:
    process_mm_info = None
    logger.warning("qwen_omni_utils not installed. ColdStartSFTDataset requires it.")


# Default audio chunk length, can be overridden by processor_config.
# NOTE: this is chunking size, NOT stage2 total-audio cap.
DEFAULT_MAX_AUDIO_LENGTH = 30


def _extract_video_url(content: Dict[str, Any]) -> Optional[str]:
    """从 video_url 或 video content 中提取视频路径。"""
    if content.get("type") == "video_url":
        url = content.get("video_url", {}).get("url", "")
        # 去掉 file:// 前缀
        if url.startswith("file://"):
            return url[7:]
        return url
    elif content.get("type") == "video":
        return content.get("video", "")
    return None


def _build_video_message_for_qwen_omni(
    video_path: str,
    video_start: Optional[float] = None,
    video_end: Optional[float] = None,
    fps: Optional[float] = None,
    max_pixels: Optional[int] = None,
    min_pixels: Optional[int] = None,
    max_frames: Optional[int] = None,
) -> Dict[str, Any]:
    """
    构建 qwen_omni_utils 可识别的视频消息格式。
    
    Args:
        video_path: 视频文件路径
        video_start: 视频起始时间（秒）
        video_end: 视频结束时间（秒）
        fps: 采样帧率
        max_pixels: 最大像素数
        min_pixels: 最小像素数
        max_frames: 最大帧数
    """
    video_dict = {
        "type": "video",
        "video": f"file://{video_path}" if not video_path.startswith("file://") else video_path,
    }
    
    if video_start is not None:
        video_dict["video_start"] = float(video_start)
    if video_end is not None:
        video_dict["video_end"] = float(video_end)
    if fps is not None:
        video_dict["fps"] = float(fps)
    if max_pixels is not None:
        video_dict["max_pixels"] = int(max_pixels)
    if min_pixels is not None:
        video_dict["min_pixels"] = int(min_pixels)
    if max_frames is not None:
        video_dict["max_frames"] = int(max_frames)
    
    return video_dict


@register_dataset("coldstart_sft")
class ColdStartSFTDataset(MultiModalIterableDataset):
    """
    Cold-start SFT 数据集，支持两阶段视频输入。
    
    数据格式示例:
    {
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": "..."}]},
            {"role": "user", "content": [
                {"type": "video_url", "video_url": {"url": "file:///path/to/video.mp4"}, "fps": 1.0, ...},
                {"type": "text", "text": "..."}
            ]},
            {"role": "assistant", "content": [{"type": "text", "text": "..."}]},
            {"role": "user", "content": [
                {"type": "text", "text": "Zoom-in video clip [30.0, 107.0] seconds:"},
                {"type": "video_url", "video_url": {"url": "file:///path/to/video.mp4"}, 
                 "video_start": 30.0, "video_end": 107.0, "fps": 4.0, ...}
            ]},
            {"role": "assistant", "content": [{"type": "text", "text": "..."}]}
        ]
    }
    """
    
    def _build_from_config(self):
        super()._build_from_config()
        self._two_stage_profile = resolve_two_stage_video_profile(
            getattr(self.config, "extra_kwargs", None)
        )
        
        if not isinstance(self.data_list, HFDataset):
            self.data_list = HFDataset.from_list(self.data_list)
            if not hasattr(self, "data_folder") or self.data_folder is None:
                self.data_folder = [None] * len(self.data_list)

    def _resolve_stage_video_params(self, content: Dict[str, Any]) -> StageVideoParams:
        """
        Resolve fast/slow sampling params by stage.
        Stage2 is identified by clip hints (video_start/video_end), otherwise Stage1.
        """
        is_stage2 = content.get("video_start") is not None or content.get("video_end") is not None
        profile = self._two_stage_profile.slow if is_stage2 else self._two_stage_profile.fast
        force_apply = self._two_stage_profile.force_apply

        if force_apply:
            return profile

        def _safe_cast(value, caster, default):
            if value is None:
                return default
            try:
                return caster(value)
            except (TypeError, ValueError):
                return default

        return StageVideoParams(
            fps=_safe_cast(content.get("fps"), float, profile.fps),
            max_frames=_safe_cast(content.get("max_frames"), int, profile.max_frames),
            max_pixels=_safe_cast(content.get("max_pixels"), int, profile.max_pixels),
            min_pixels=_safe_cast(content.get("min_pixels"), int, profile.min_pixels),
        )

    @staticmethod
    def _infer_duration_from_frames(frames: np.ndarray, sample_fps: float) -> float:
        if sample_fps is None or sample_fps <= 0:
            return 0.0
        frame_count = int(frames.shape[0]) if hasattr(frames, "shape") else len(frames)
        if frame_count <= 0:
            return 0.0
        return float(frame_count / sample_fps)
    
    def _load_video_with_params(
        self,
        video_path: str,
        data_folder: Optional[str],
        video_start: Optional[float] = None,
        video_end: Optional[float] = None,
        fps: Optional[float] = None,
        max_pixels: Optional[int] = None,
        min_pixels: Optional[int] = None,
        max_frames: Optional[int] = None,
    ) -> Tuple[np.ndarray, float, Optional[np.ndarray]]:
        """
        使用 qwen_omni_utils 加载视频，支持裁剪参数。
        
        Returns:
            (video_frames, sample_fps, extracted_audio)
        """
        if data_folder is not None:
            full_path = os.path.join(data_folder, video_path)
        else:
            full_path = video_path
        
        # 构建 qwen_omni_utils 需要的消息格式
        video_dict = _build_video_message_for_qwen_omni(
            video_path=full_path,
            video_start=video_start,
            video_end=video_end,
            fps=fps or self.config.fps,
            max_pixels=max_pixels or self.config.video_max_pixels,
            min_pixels=min_pixels or self.config.video_min_pixels,
            max_frames=max_frames or self.config.video_max_frames,
        )
        
        messages = [{"role": "user", "content": [video_dict]}]
        use_audio_in_video = self.config.extra_kwargs.get("use_audio_in_video", False)
        
        audios, _, videos, video_kwargs = process_mm_info(
            messages,
            use_audio_in_video=use_audio_in_video,
            return_video_kwargs=True,
        )
        
        extracted_audio = None
        if use_audio_in_video and audios and len(audios) > 0:
            extracted_audio = audios[0]
        
        if videos and len(videos) > 0:
            video_frames = videos[0]
            if isinstance(video_frames, torch.Tensor):
                video_frames = video_frames.numpy()
            elif not isinstance(video_frames, np.ndarray):
                video_frames = np.array(video_frames)
            
            sample_fps = fps or self.config.fps
            if isinstance(video_kwargs, dict):
                sampled_fps = video_kwargs.get("fps", [])
                if isinstance(sampled_fps, list) and len(sampled_fps) > 0:
                    sample_fps = float(sampled_fps[0])
            return video_frames, sample_fps, extracted_audio
        else:
            raise ValueError(f"No video frames returned for {full_path}")
    
    def load_from_json(self, data: Dict[str, Any], data_folder: Optional[str] = None) -> Dict[str, torch.Tensor]:
        """
        从 JSON 数据加载并处理多模态输入。
        
        支持的 content 类型:
        - text: 文本
        - video_url: 视频（支持 video_start/video_end 裁剪）
        - image_url: 图像
        - audio_url: 音频
        """
        images = []
        audios = []
        videos = []
        messages = data["messages"]
        new_messages = []
        kwargs = {"fps": [], "video_durations": [], "video_has_audio": [], "debug_video_paths": []}
        extra_kwargs = getattr(self.config, "extra_kwargs", None) or {}
        use_audio_in_video = bool(extra_kwargs.get("use_audio_in_video", False))
        max_audio_length = getattr(self.processor, "audio_max_length", DEFAULT_MAX_AUDIO_LENGTH)
        stage2_short_threshold_sec = float(
            extra_kwargs.get("stage2_short_threshold_sec", STAGE2_SHORT_THRESHOLD_SEC)
        )
        stage2_audio_max_sec = float(
            extra_kwargs.get("stage2_audio_max_sec", STAGE2_AUDIO_MAX_SEC)
        )
        
        for message in messages:
            new_content = []
            for content in message["content"]:
                content_type = content.get("type", "")
                
                if content_type == "image_url":
                    images.append(self.load_image(
                        content["image_url"]["url"], 
                        data_folder=data_folder
                    ))
                    new_content.append(content)
                
                elif content_type == "audio_url":
                    audio_url = content["audio_url"]["url"]
                    # Skip placeholders from video extraction
                    if audio_url == "from_video":
                        continue
                    
                    loaded_audios = self.load_audio(
                        audio_url,
                        sr=self.processor.sampling_rate,
                        data_folder=data_folder,
                    )
                    audio_splits = []
                    # Split audio into chunks
                    for i in range(0, len(loaded_audios), max_audio_length * self.processor.sampling_rate):
                        audio_splits.append(
                            loaded_audios[i : i + max_audio_length * self.processor.sampling_rate]
                        )
                    for _ in range(len(audio_splits)):
                        new_content.append(content)
                    audios.extend(audio_splits)
                
                elif content_type == "video_url":
                    # 提取视频参数
                    video_url = content["video_url"]["url"]
                    if video_url.startswith("file://"):
                        video_url = video_url[7:]
                    
                    video_start = content.get("video_start")
                    video_end = content.get("video_end")
                    is_stage2 = video_start is not None or video_end is not None

                    stage_video_params = self._resolve_stage_video_params(content)
                    
                    # 使用自定义方法加载视频
                    frames, sample_fps, extracted_audio = self._load_video_with_params(
                        video_path=video_url,
                        data_folder=data_folder,
                        video_start=video_start,
                        video_end=video_end,
                        fps=stage_video_params.fps,
                        max_pixels=stage_video_params.max_pixels,
                        min_pixels=stage_video_params.min_pixels,
                        max_frames=stage_video_params.max_frames,
                    )
                    
                    videos.append(frames)
                    kwargs["fps"].append(float(sample_fps))
                    kwargs["debug_video_paths"].append(video_url)

                    # 保证每个视频都有 duration，且顺序与 videos 严格一致
                    video_duration = content.get("duration")
                    if video_duration is None and video_start is not None and video_end is not None:
                        video_duration = float(video_end) - float(video_start)
                    if video_duration is None:
                        video_duration = self._infer_duration_from_frames(frames, sample_fps)
                    kwargs["video_durations"].append(max(float(video_duration), 0.0))
                    
                    # 处理从视频中提取的音频
                    if use_audio_in_video and extracted_audio is not None:
                        # Stage2 explicit audio cap policy:
                        # keep full visual clip coverage, cap audio to first 60s
                        # only when clip itself is longer than threshold.
                        if (
                            is_stage2
                            and float(video_duration) > float(stage2_short_threshold_sec)
                            and float(stage2_audio_max_sec) > 0.0
                            and hasattr(self.processor, "sampling_rate")
                        ):
                            cap_samples = int(float(stage2_audio_max_sec) * self.processor.sampling_rate)
                            if cap_samples > 0:
                                extracted_audio = extracted_audio[:cap_samples]

                        if len(extracted_audio) == 0:
                            kwargs["video_has_audio"].append(False)
                            new_content.append(content)
                            continue

                        if hasattr(self.processor, "sampling_rate"):
                            min_audio_samples = 2 * self.processor.sampling_rate
                            if len(extracted_audio) >= min_audio_samples:
                                audios.append(extracted_audio)
                                kwargs["video_has_audio"].append(True)
                            else:
                                kwargs["video_has_audio"].append(False)
                        else:
                            audios.append(extracted_audio)
                            kwargs["video_has_audio"].append(True)
                    else:
                        kwargs["video_has_audio"].append(False)
                    
                    new_content.append(content)
                
                else:
                    # text or other types
                    new_content.append(content)
            
            message["content"] = new_content
            new_messages.append(message)
        
        messages = new_messages
        
        # Convert to HuggingFace format
        hf_messages = TrainUtilities.convert_open_to_hf(messages)
        
        if len(images) == 0:
            images = None
        if len(audios) == 0:
            audios = None
        if len(videos) == 0:
            videos = None
        
        # 获取 TimeAnchor 配置
        enable_time_anchors = self.config.extra_kwargs.get("enable_time_anchors", True)
        kwargs["enable_time_anchors"] = enable_time_anchors
        kwargs["use_audio_in_video"] = bool(use_audio_in_video and any(kwargs["video_has_audio"]))
        kwargs["debug_sample_id"] = data.get("sample_id") or data.get("id") or data.get("video_id")

        if len(kwargs["fps"]) == 0:
            kwargs.pop("fps")
        if len(kwargs["video_durations"]) == 0:
            kwargs.pop("video_durations")
        
        inputs = self.processor.process(
            images=images,
            hf_messages=hf_messages,
            audios=audios,
            videos=videos,
            sampling_rate=self.processor.sampling_rate,
            **kwargs,
        )
        
        return inputs
    
    def load_from_hf(self, data: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        return self.load_from_json(data, data_folder=None)
    
    def get_collator(self):
        return VisionCollator(self.processor)
