"""
用途: 提供 OmniReasoner tool-use + 两阶段视频推理引擎。

主要逻辑:
- 加载 Qwen2.5-Omni thinker/full checkpoint
- 第一阶段全视频 fast scan，解析 <interval> 或 <answer>
- 第二阶段按 interval 构造 zoom clip，并生成最终答案
- 返回包含 stage1/stage2/metadata 的结构化结果

输入:
- video_path: 视频路径
- prompt: 用户问题
- generation_kwargs: 生成参数

输出:
- TwoStageResult: 两阶段推理结果
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

try:
    import torch
except ImportError:
    class _MissingCuda:
        @staticmethod
        def is_available() -> bool:
            return False

        @staticmethod
        def empty_cache() -> None:
            return None

        class OutOfMemoryError(RuntimeError):
            pass

    class _MissingTorch:
        cuda = _MissingCuda()

        @staticmethod
        def inference_mode():
            raise ImportError(
                "torch is required for OmniReasonerInfer model execution. "
                "Install torch in the inference environment."
            )

    torch = _MissingTorch()

from open_r1.two_stage.constants import (
    FAST_FPS,
    FAST_MAX_FRAMES,
    FAST_VIDEO_MAX_PIXELS,
    FIRST_STAGE_PREFIX,
    SECOND_STAGE_PREFIX,
    SLOW_FPS,
    SLOW_MAX_FRAMES,
    SLOW_VIDEO_MAX_PIXELS,
    STAGE2_AUDIO_MAX_SEC,
    STAGE2_SHORT_THRESHOLD_SEC,
    SYSTEM_CORE_PROMPT,
)
from open_r1.trainer.format_utils import check_new_format, extract_interval_content
def apply_all_patches() -> None:
    from open_r1.trainer.monkey_patches import apply_all_patches as _apply_all_patches

    _apply_all_patches()


LOGGER = logging.getLogger(__name__)
STAGE_SEPARATOR = "\n<|stage_sep|>\n"


@dataclass
class TwoStageConfig:
    pretrained: str
    device: str = "cuda"
    device_map: str = "auto"
    attn_implementation: str = "flash_attention_2"
    use_two_stage: bool = True
    use_audio_in_video: bool = True
    fast_fps: float = FAST_FPS
    fast_max_frames: int = FAST_MAX_FRAMES
    fast_max_pixels: int = FAST_VIDEO_MAX_PIXELS
    slow_fps: float = SLOW_FPS
    slow_max_frames: int = SLOW_MAX_FRAMES
    slow_max_pixels: int = SLOW_VIDEO_MAX_PIXELS
    max_new_tokens: int = 10240
    min_interval_length: float = 4.0
    system_prompt: str = SYSTEM_CORE_PROMPT
    stage1_system_prompt: Optional[str] = None
    stage2_system_prompt: Optional[str] = None
    use_cache: bool = True
    enable_timeanchor_patch: bool = True
    insert_time_anchors: bool = True
    drop_tool_return_media: bool = False


@dataclass
class Stage1Decision:
    requested_zoom: bool
    interval: Optional[List[float]]
    format_valid: bool
    format_type: str
    has_interval: bool
    has_answer: bool


@dataclass
class Stage1MediaCache:
    video_path: str
    prompt: str
    duration: float
    use_audio: bool
    stage1_content: list
    stage1_messages: list
    audios: Any
    images: Any
    videos: Any
    video_kwargs: Dict[str, Any]


@dataclass
class TwoStageResult:
    final_output: str
    stage1_output: str
    stage2_output: Optional[str] = None
    requested_zoom: bool = False
    interval: Optional[List[float]] = None
    stage2_mode: str = "none"
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def answer_text(self) -> str:
        matches = re.findall(r"<answer>\s*(.*?)\s*</answer>", self.final_output, re.DOTALL)
        return matches[-1].strip() if matches else ""


def _prepend_stage1_action(text: str) -> str:
    text = str(text or "")
    if text.startswith(FIRST_STAGE_PREFIX):
        return text
    return f"{FIRST_STAGE_PREFIX}\n\n{text}" if text else FIRST_STAGE_PREFIX


def _append_stage2_action(text: str) -> str:
    text = str(text or "")
    if SECOND_STAGE_PREFIX in text:
        return text
    return f"{text}\n{SECOND_STAGE_PREFIX}" if text else SECOND_STAGE_PREFIX


def _safe_video_duration_seconds(video_path: str, default: float = 60.0) -> float:
    try:
        from decord import VideoReader, cpu as decord_cpu

        vr = VideoReader(video_path, ctx=decord_cpu(0))
        fps = float(vr.get_avg_fps())
        n_frames = int(len(vr))
        del vr
        return float(n_frames / max(fps, 1e-6))
    except Exception:
        return float(default)


def _validate_interval(
    interval: List[float],
    duration: float,
    min_length: float = 4.0,
) -> Optional[List[float]]:
    if not interval or len(interval) < 2:
        return None

    start, end = float(interval[0]), float(interval[1])
    duration = float(duration)
    if start < 0 or end < 0 or duration <= 0:
        return None
    if start > end:
        start, end = end, start

    start = max(0.0, min(start, duration))
    end = max(0.0, min(end, duration))
    if end <= start:
        return None

    target_len = min(float(min_length), duration)
    if end - start < target_len:
        center = (start + end) / 2.0
        start = max(0.0, center - target_len / 2.0)
        end = min(duration, start + target_len)
        start = max(0.0, end - target_len)

    return [float(start), float(end)]


def _extract_interval_lenient(text: str) -> List[List[float]]:
    intervals: List[List[float]] = []
    for match in re.finditer(r"<interval>(.*?)</interval>", str(text), re.DOTALL):
        numbers = re.findall(r"[\d.]+", match.group(1))
        if len(numbers) < 2:
            continue
        try:
            start, end = float(numbers[0]), float(numbers[1])
        except ValueError:
            continue
        if end > start:
            intervals.append([start, end])
    return intervals


class OmniReasonerInfer:
    def __init__(self, config: TwoStageConfig) -> None:
        self.config = config
        self.stage1_system_prompt = config.stage1_system_prompt or config.system_prompt
        self.stage2_system_prompt = config.stage2_system_prompt or config.system_prompt
        self._is_thinker_only = False
        self.timeanchor_patch_mode = "disabled"
        if config.enable_timeanchor_patch:
            apply_all_patches()
            self.timeanchor_patch_mode = "rl"
        self._load_backend()

    @classmethod
    def from_pretrained(cls, pretrained: str, **kwargs: Any) -> "OmniReasonerInfer":
        return cls(TwoStageConfig(pretrained=pretrained, **kwargs))

    @staticmethod
    def parse_stage1_decision(stage1_output: str, duration: float) -> Stage1Decision:
        is_valid, fmt_type, _has_think, has_interval, has_answer = check_new_format(
            stage1_output
        )
        should_zoom = bool(is_valid and fmt_type == "interval")
        intervals = extract_interval_content(stage1_output)

        if not intervals:
            intervals = _extract_interval_lenient(stage1_output)
        if not should_zoom and intervals:
            should_zoom = True

        normalized = _validate_interval(intervals[0], duration) if intervals else None
        return Stage1Decision(
            requested_zoom=bool(should_zoom and normalized is not None),
            interval=normalized,
            format_valid=bool(is_valid),
            format_type="interval" if normalized is not None else str(fmt_type),
            has_interval=bool(has_interval or intervals),
            has_answer=bool(has_answer),
        )

    def generate(
        self,
        video_path: str,
        prompt: str,
        generation_kwargs: Optional[Dict[str, Any]] = None,
    ) -> str:
        return self.generate_result(video_path, prompt, generation_kwargs).final_output

    def generate_result(
        self,
        video_path: str,
        prompt: str,
        generation_kwargs: Optional[Dict[str, Any]] = None,
        stage1_cache: Optional[Stage1MediaCache] = None,
    ) -> TwoStageResult:
        gen_kwargs = self._prepare_gen_kwargs(generation_kwargs or {})
        if not self.config.use_two_stage:
            output = self._run_single_stage(video_path, prompt, gen_kwargs)
            return TwoStageResult(final_output=output, stage1_output=output)
        return self._run_two_stage(video_path, prompt, gen_kwargs, stage1_cache)

    def generate_image_audio_result(
        self,
        image_path: Optional[str],
        audio_path: Optional[str],
        prompt: str,
        generation_kwargs: Optional[Dict[str, Any]] = None,
    ) -> TwoStageResult:
        gen_kwargs = self._prepare_gen_kwargs(generation_kwargs or {})
        content = []
        if image_path:
            content.append({"type": "image", "image": image_path})
        if audio_path:
            content.append({"type": "audio", "audio": audio_path})
        content.append({"type": "text", "text": prompt})
        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": self.stage2_system_prompt}],
            },
            {"role": "user", "content": content},
        ]
        mm_info = self.process_mm_info(
            messages,
            use_audio_in_video=False,
            return_video_kwargs=True,
        )
        audios, images, videos, video_kwargs = self._split_mm_info(mm_info)
        output = self._model_generate(
            messages,
            audios,
            images,
            videos,
            gen_kwargs,
            use_audio=False,
            video_kwargs=video_kwargs,
        )
        return TwoStageResult(
            final_output=output,
            stage1_output=output,
            requested_zoom=False,
            stage2_mode="image_audio",
            metadata={
                "media_type": "image_audio",
                "image_path": image_path,
                "audio_path": audio_path,
                "format_type": "answer",
            },
        )

    def generate_stage1_only_result(
        self,
        video_path: str,
        prompt: str,
        generation_kwargs: Optional[Dict[str, Any]] = None,
        stage1_cache: Optional[Stage1MediaCache] = None,
    ) -> TwoStageResult:
        gen_kwargs = self._prepare_gen_kwargs(generation_kwargs or {})
        cache = stage1_cache or self.prepare_stage1_media(video_path, prompt)
        output = self._model_generate(
            cache.stage1_messages,
            cache.audios,
            cache.images,
            cache.videos,
            gen_kwargs,
            use_audio=cache.use_audio,
            video_durations=[cache.duration],
            video_kwargs=cache.video_kwargs,
        )
        decision = self.parse_stage1_decision(output, cache.duration)
        return TwoStageResult(
            final_output=output,
            stage1_output=output,
            requested_zoom=bool(decision.requested_zoom),
            interval=decision.interval,
            metadata={
                "duration": cache.duration,
                "format_valid": decision.format_valid,
                "format_type": decision.format_type,
                "stage1_only": True,
            },
        )

    def generate_group(
        self,
        video_path: str,
        prompt: str,
        num_generations: int,
        generation_kwargs: Optional[Dict[str, Any]] = None,
    ) -> List[TwoStageResult]:
        stage1_cache = self.prepare_stage1_media(video_path, prompt)
        return [
            self.generate_result(
                video_path=video_path,
                prompt=prompt,
                generation_kwargs=generation_kwargs,
                stage1_cache=stage1_cache,
            )
            for _ in range(int(num_generations))
        ]

    def _load_backend(self) -> None:
        try:
            from qwen_omni_utils import process_mm_info
        except ImportError as exc:
            raise ImportError(
                "qwen_omni_utils is required. Install qwen-omni-utils[decord] "
                "in the server inference environment."
            ) from exc

        from transformers import AutoConfig, Qwen2_5OmniProcessor

        try:
            from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import (
                Qwen2_5OmniThinkerConfig,
            )
            from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import (
                Qwen2_5OmniThinkerForConditionalGeneration,
            )
        except ImportError:
            Qwen2_5OmniThinkerConfig = None
            Qwen2_5OmniThinkerForConditionalGeneration = None

        if Qwen2_5OmniThinkerConfig is not None:
            try:
                AutoConfig.register("qwen2_5_omni_thinker", Qwen2_5OmniThinkerConfig)
            except ValueError:
                pass

        self.process_mm_info = process_mm_info
        self.processor = Qwen2_5OmniProcessor.from_pretrained(self.config.pretrained)
        self.tokenizer = self.processor.tokenizer

        load_kwargs = {
            "torch_dtype": "auto",
            "device_map": self.config.device_map,
            "attn_implementation": self.config.attn_implementation,
        }
        if self.config.device_map != "auto":
            load_kwargs["device_map"] = self.config.device_map

        try:
            model_config = AutoConfig.from_pretrained(self.config.pretrained)
        except (ValueError, KeyError):
            if Qwen2_5OmniThinkerConfig is None:
                raise
            model_config = Qwen2_5OmniThinkerConfig.from_pretrained(
                self.config.pretrained
            )

        if (
            Qwen2_5OmniThinkerConfig is not None
            and Qwen2_5OmniThinkerForConditionalGeneration is not None
            and isinstance(model_config, Qwen2_5OmniThinkerConfig)
        ):
            self.model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
                self.config.pretrained, **load_kwargs
            )
            self._is_thinker_only = True
        elif Qwen2_5OmniThinkerForConditionalGeneration is not None:
            self.model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
                self.config.pretrained, **load_kwargs
            )
            self._is_thinker_only = True
        else:
            from transformers import Qwen2_5OmniForConditionalGeneration

            tp_plan = Qwen2_5OmniForConditionalGeneration._tp_plan
            Qwen2_5OmniForConditionalGeneration._tp_plan = (
                [] if tp_plan is None else tp_plan
            )
            self.model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
                self.config.pretrained, **load_kwargs
            )
            self.model.disable_talker()
            self._is_thinker_only = False

        self.model.eval()

    def _prepare_gen_kwargs(self, gen_kwargs: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(gen_kwargs)
        out.pop("until", None)
        out.setdefault("max_new_tokens", self.config.max_new_tokens)
        out.setdefault("temperature", 0)
        out.setdefault("top_p", None)
        out.setdefault("num_beams", 1)
        return out

    def _check_if_video_has_audio(self, video_path: str) -> bool:
        try:
            from moviepy import VideoFileClip

            clip = VideoFileClip(video_path)
            has_audio = clip.audio is not None
            clip.close()
            return bool(has_audio)
        except Exception:
            return False

    @staticmethod
    def _split_mm_info(mm_info: Any):
        if not isinstance(mm_info, tuple):
            raise ValueError("process_mm_info output must be a tuple")
        if len(mm_info) == 4:
            audios, images, videos, video_kwargs = mm_info
            return audios, images, videos, video_kwargs or {}
        if len(mm_info) == 3:
            audios, images, videos = mm_info
            return audios, images, videos, {}
        raise ValueError(f"Unexpected process_mm_info output length: {len(mm_info)}")

    @staticmethod
    def _merge_mm_list(list_a: Any, list_b: Any):
        if list_a is None and list_b is None:
            return None
        merged = list(list_a or []) + list(list_b or [])
        return merged if merged else None

    @staticmethod
    def _merge_video_kwargs(kwargs_a: Optional[Dict[str, Any]], kwargs_b: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        merged: Dict[str, Any] = {}
        for src in (kwargs_a or {}, kwargs_b or {}):
            for key, value in src.items():
                if isinstance(value, list):
                    existing = merged.get(key)
                    merged[key] = list(existing or []) + list(value)
                else:
                    merged[key] = value
        return merged

    def _model_generate(
        self,
        messages: list,
        audios: Any,
        images: Any,
        videos: Any,
        gen_kwargs: Dict[str, Any],
        use_audio: bool,
        video_durations: Optional[List[float]] = None,
        video_kwargs: Optional[Dict[str, Any]] = None,
    ) -> str:
        text = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        processor_kwargs: Dict[str, Any] = {}
        if self.config.enable_timeanchor_patch and video_durations is not None:
            processor_kwargs["video_durations"] = video_durations
            processor_kwargs["enable_time_anchors"] = bool(
                self.config.insert_time_anchors
            )
        if video_kwargs:
            processor_kwargs.update(video_kwargs)
        if not self.config.enable_timeanchor_patch and isinstance(
            processor_kwargs.get("fps"), list
        ):
            fps_values = processor_kwargs.get("fps") or []
            processor_kwargs["fps"] = fps_values[0] if fps_values else None

        inputs = self.processor(
            text=text,
            audio=audios,
            images=images,
            videos=videos,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=use_audio,
            **processor_kwargs,
        )
        target_device = "cuda" if self.config.device_map == "auto" else self.model.device
        inputs = inputs.to(target_device).to(self.model.dtype)

        do_sample = float(gen_kwargs.get("temperature") or 0) > 0
        temperature = gen_kwargs["temperature"] if do_sample else None
        pad_token_id = self.tokenizer.pad_token_id or self.tokenizer.eos_token_id

        generate_kwargs = {
            "eos_token_id": self.tokenizer.eos_token_id,
            "pad_token_id": pad_token_id,
            "do_sample": do_sample,
            "temperature": temperature,
            "top_p": gen_kwargs.get("top_p"),
            "num_beams": gen_kwargs.get("num_beams", 1),
            "max_new_tokens": gen_kwargs.get("max_new_tokens", self.config.max_new_tokens),
            "use_cache": self.config.use_cache,
        }
        with torch.inference_mode():
            if self._is_thinker_only:
                generated = self.model.generate(**inputs, **generate_kwargs)
            else:
                generated = self.model.generate(
                    **inputs,
                    **generate_kwargs,
                    return_audio=False,
                    use_audio_in_video=use_audio,
                    thinker_do_sample=do_sample,
                    thinker_max_new_tokens=generate_kwargs["max_new_tokens"],
                )

        trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated)
        ]
        decoded = self.processor.batch_decode(
            trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return decoded[0] if decoded else ""

    def prepare_stage1_media(self, video_path: str, prompt: str) -> Stage1MediaCache:
        duration = _safe_video_duration_seconds(video_path)
        use_audio = self.config.use_audio_in_video and self._check_if_video_has_audio(
            video_path
        )
        stage1_content = [
            {
                "type": "video",
                "video": video_path,
                "fps": self.config.fast_fps,
                "max_pixels": self.config.fast_max_pixels,
                "min_pixels": self.config.fast_max_pixels,
                "max_frames": self.config.fast_max_frames,
            },
            {"type": "text", "text": _prepend_stage1_action(prompt)},
        ]
        stage1_messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": self.stage1_system_prompt}],
            },
            {"role": "user", "content": stage1_content},
        ]
        mm_info = self.process_mm_info(
            stage1_messages,
            use_audio_in_video=use_audio,
            return_video_kwargs=True,
        )
        audios, images, videos, video_kwargs = self._split_mm_info(mm_info)
        return Stage1MediaCache(
            video_path=video_path,
            prompt=prompt,
            duration=duration,
            use_audio=use_audio,
            stage1_content=stage1_content,
            stage1_messages=stage1_messages,
            audios=audios,
            images=images,
            videos=videos,
            video_kwargs=video_kwargs,
        )

    def _run_two_stage(
        self,
        video_path: str,
        prompt: str,
        gen_kwargs: Dict[str, Any],
        stage1_cache: Optional[Stage1MediaCache] = None,
    ) -> TwoStageResult:
        cache = stage1_cache or self.prepare_stage1_media(video_path, prompt)
        duration = cache.duration
        use_audio = cache.use_audio
        stage1_output = self._model_generate(
            cache.stage1_messages,
            cache.audios,
            cache.images,
            cache.videos,
            gen_kwargs,
            use_audio=use_audio,
            video_durations=[duration],
            video_kwargs=cache.video_kwargs,
        )

        decision = self.parse_stage1_decision(stage1_output, duration)
        if not decision.requested_zoom or decision.interval is None:
            return TwoStageResult(
                final_output=stage1_output,
                stage1_output=stage1_output,
                requested_zoom=False,
                metadata={
                    "duration": duration,
                    "format_valid": decision.format_valid,
                    "format_type": decision.format_type,
                },
            )

        interval_start, interval_end = decision.interval
        try:
            (
                stage2_content,
                s2_audios,
                s2_images,
                s2_videos,
                s2_video_kwargs,
                stage2_mode,
                clip_len,
                audio_len,
                effective_fps,
            ) = self._prepare_stage2_zoom_mm(
                video_path, interval_start, interval_end, use_audio
            )
            full_messages = [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": self.stage2_system_prompt}],
                },
                {"role": "user", "content": cache.stage1_content},
                {"role": "assistant", "content": [{"type": "text", "text": stage1_output}]},
                {"role": "user", "content": stage2_content},
            ]
            merged_audios = self._merge_mm_list(cache.audios, s2_audios)
            merged_images = self._merge_mm_list(cache.images, s2_images)
            merged_videos = self._merge_mm_list(cache.videos, s2_videos)
            merged_video_kwargs = self._merge_video_kwargs(
                cache.video_kwargs, s2_video_kwargs
            )
            video_durations = [duration]
            if s2_videos is not None and len(s2_videos) > 0:
                video_durations.append(max(0.0, interval_end - interval_start))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            stage2_output = self._model_generate(
                full_messages,
                merged_audios,
                merged_images,
                merged_videos,
                gen_kwargs,
                use_audio=use_audio,
                video_durations=video_durations,
                video_kwargs=merged_video_kwargs,
            )
            final_output = f"{stage1_output}{STAGE_SEPARATOR}{stage2_output}"
            return TwoStageResult(
                final_output=final_output,
                stage1_output=stage1_output,
                stage2_output=stage2_output,
                requested_zoom=True,
                interval=decision.interval,
                stage2_mode=stage2_mode,
                metadata={
                    "duration": duration,
                    "format_valid": decision.format_valid,
                    "format_type": decision.format_type,
                    "clip_len": clip_len,
                    "audio_len": audio_len,
                    "effective_fps": effective_fps,
                    "drop_tool_return_media": bool(self.config.drop_tool_return_media),
                },
            )
        except torch.cuda.OutOfMemoryError:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return TwoStageResult(
                final_output=f"{stage1_output}{STAGE_SEPARATOR}[STAGE2_OOM]",
                stage1_output=stage1_output,
                stage2_output="[STAGE2_OOM]",
                requested_zoom=True,
                interval=decision.interval,
                stage2_mode="oom",
                metadata={"duration": duration, "error": "stage2_oom"},
            )

    def _prepare_stage2_zoom_mm(
        self,
        video_path: str,
        interval_start: float,
        interval_end: float,
        use_audio: bool,
    ):
        clip_len = max(float(interval_end) - float(interval_start), 0.0)
        stage2_text = _append_stage2_action(
            f"Zoom-in video clip [{interval_start:.1f}, {interval_end:.1f}] seconds:"
        )

        if self.config.drop_tool_return_media:
            return (
                [{"type": "text", "text": stage2_text}],
                None,
                None,
                None,
                {},
                "text_only_tool_response",
                clip_len,
                0.0,
                0.0,
            )

        if clip_len <= float(STAGE2_SHORT_THRESHOLD_SEC) or not use_audio:
            stage2_content = [
                {"type": "text", "text": stage2_text},
                {
                    "type": "video",
                    "video": video_path,
                    "video_start": float(interval_start),
                    "video_end": float(interval_end),
                    "fps": self.config.slow_fps,
                    "max_pixels": self.config.slow_max_pixels,
                    "min_pixels": self.config.slow_max_pixels,
                    "max_frames": self.config.slow_max_frames,
                },
            ]
            mm_info = self.process_mm_info(
                [{"role": "user", "content": stage2_content}],
                use_audio_in_video=use_audio,
                return_video_kwargs=True,
            )
            audios, images, videos, video_kwargs = self._split_mm_info(mm_info)
            return (
                stage2_content,
                audios,
                images,
                videos,
                video_kwargs,
                "passthrough",
                clip_len,
                clip_len,
                float(self.config.slow_fps),
            )

        video_only_content = [
            {
                "type": "video",
                "video": video_path,
                "video_start": float(interval_start),
                "video_end": float(interval_end),
                "fps": self.config.slow_fps,
                "max_pixels": self.config.slow_max_pixels,
                "min_pixels": self.config.slow_max_pixels,
                "max_frames": self.config.slow_max_frames,
            }
        ]
        video_mm = self.process_mm_info(
            [{"role": "user", "content": video_only_content}],
            use_audio_in_video=False,
            return_video_kwargs=True,
        )
        _, images, videos, video_kwargs = self._split_mm_info(video_mm)
        if not videos:
            raise RuntimeError("runtime stage2 preprocess returned no video tensor")

        fps_val = video_kwargs.get("fps", self.config.slow_fps)
        if isinstance(fps_val, list):
            effective_fps = float(fps_val[0]) if fps_val else float(self.config.slow_fps)
        else:
            effective_fps = float(fps_val)

        audio_end = min(float(interval_end), float(interval_start) + STAGE2_AUDIO_MAX_SEC)
        audio_mm = self.process_mm_info(
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "audio",
                            "audio": video_path,
                            "audio_start": float(interval_start),
                            "audio_end": float(audio_end),
                        }
                    ],
                }
            ],
            use_audio_in_video=False,
        )
        audios, _, _ = audio_mm
        if not audios:
            raise RuntimeError("runtime stage2 audio extraction returned no waveform")

        stage2_content = [
            {"type": "text", "text": stage2_text},
            {
                "type": "video",
                "video": videos[0],
                "fps": float(effective_fps),
                "max_frames": int(self.config.slow_max_frames),
            },
        ]
        return (
            stage2_content,
            list(audios),
            images,
            [videos[0]],
            {"fps": [effective_fps]},
            "runtime_tensor_audio",
            clip_len,
            max(0.0, audio_end - interval_start),
            effective_fps,
        )

    def _run_single_stage(
        self,
        video_path: str,
        prompt: str,
        gen_kwargs: Dict[str, Any],
    ) -> str:
        duration = _safe_video_duration_seconds(video_path)
        use_audio = self.config.use_audio_in_video and self._check_if_video_has_audio(
            video_path
        )
        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": self.stage2_system_prompt}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": video_path},
                    {"type": "text", "text": prompt},
                ],
            },
        ]
        mm_info = self.process_mm_info(
            messages,
            use_audio_in_video=use_audio,
            return_video_kwargs=True,
        )
        audios, images, videos, video_kwargs = self._split_mm_info(mm_info)
        return self._model_generate(
            messages,
            audios,
            images,
            videos,
            gen_kwargs,
            use_audio=use_audio,
            video_durations=[duration],
            video_kwargs=video_kwargs,
        )
