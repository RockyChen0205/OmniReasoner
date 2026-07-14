# Copyright 2020-2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import copy
import os
import random
import re
import textwrap
import threading
import time
from collections import defaultdict, deque
from collections.abc import Sized
from contextlib import nullcontext
from datetime import timedelta
from typing import Any, Callable, Optional, Union

import datasets
import faulthandler
import numpy as np
import signal
import torch
import torch.distributed
import torch.utils.data
import transformers
from accelerate.utils import (
    gather,
    gather_object,
    is_peft_model,
    set_seed,
)
from datasets import Dataset, IterableDataset
from decord import VideoReader, cpu  # pip install decord
from packaging import version
from PIL import Image, ImageDraw, ImageFont
from qwen_omni_utils import process_mm_info
from torch import nn
from torch.utils.data import DataLoader, Sampler
from torchvision import transforms
from torchvision.transforms import InterpolationMode

# Shared two-stage constants (used by both training and inference to avoid drift)
try:
    from two_stage.constants import (  # type: ignore
        FAST_FPS,
        FAST_MAX_FRAMES,
        FAST_VIDEO_MAX_PIXELS,
        FIRST_STAGE_PREFIX,
        SECOND_STAGE_PREFIX,
        SLOW_FPS,
        SLOW_MAX_FRAMES,
        SLOW_VIDEO_MAX_PIXELS,
        SYSTEM_CORE_PROMPT,
        VIDEO_IMAGE_FACTOR,
    )
except Exception:  # pragma: no cover
    from open_r1.two_stage.constants import (  # type: ignore
        FAST_FPS,
        FAST_MAX_FRAMES,
        FAST_VIDEO_MAX_PIXELS,
        FIRST_STAGE_PREFIX,
        SECOND_STAGE_PREFIX,
        SLOW_FPS,
        SLOW_MAX_FRAMES,
        SLOW_VIDEO_MAX_PIXELS,
        SYSTEM_CORE_PROMPT,
        VIDEO_IMAGE_FACTOR,
    )

# ============================================================================
# Async prefetch helpers (no library modifications, no multi-threading)
# - Use DataLoader worker *processes* to pre-decode audio/video via process_mm_info.
# - Main process will reuse the prefetched result to overlap CPU decode with GPU rollout.
# ============================================================================


def _env_flag(name: str, default: str = "0") -> bool:
    v = str(os.getenv(name, default)).strip().lower()
    return v in {"1", "true", "yes", "y", "on"}


_FAULTHANDLER_FILE = None


def _install_faulthandler_signal() -> None:
    global _FAULTHANDLER_FILE
    if not _env_flag("OR_FAULTHANDLER_TRACE", default="1"):
        return
    if not hasattr(signal, "SIGUSR1"):
        return
    try:
        dump_dir = os.getenv(
            "OR_FAULTHANDLER_DIR",
            "omni_stack_dumps",
        )
        os.makedirs(dump_dir, exist_ok=True)
        rank = os.getenv("RANK", "na")
        path = os.path.join(dump_dir, f"stack_rank{rank}_pid{os.getpid()}.log")
        _FAULTHANDLER_FILE = open(path, "a", buffering=1)
        print(
            f"[FAULTHANDLER] rank={rank} pid={os.getpid()} dump_file={path}",
            flush=True,
        )
        faulthandler.enable(file=_FAULTHANDLER_FILE)
        faulthandler.register(
            signal.SIGUSR1,
            file=_FAULTHANDLER_FILE,
            all_threads=True,
            chain=False,
        )
    except Exception:
        pass


_install_faulthandler_signal()


def _maybe_empty_cache() -> None:
    """Optionally call torch.cuda.empty_cache() (very slow, forces sync).

    Enable only when debugging memory fragmentation:
    - CUDA_EMPTY_CACHE=1
    """
    try:
        if _env_flag("CUDA_EMPTY_CACHE", default="0") and torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        # Best-effort only; never fail training because of cache cleanup.
        pass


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


def _build_logged_trajectory(
    stage1_text: str,
    stage2_text: str | None = None,
    include_stage2: bool = False,
) -> str:
    stage1_text = str(stage1_text or "")
    if not include_stage2:
        return stage1_text
    stage2_text = str(stage2_text or "")
    return f"{stage1_text}\n<STAGE2>\n{stage2_text}"


def _safe_video_duration_seconds(video_path: str, default: float = 60.0) -> float:
    """Best-effort video duration probe.

    Notes:
    - This opens the video container (decord VideoReader). It can be expensive, so prefer using the
      DataLoader prefetch-provided duration when available.
    """
    try:
        vr = VideoReader(video_path, ctx=cpu(0))
        fps = float(vr.get_avg_fps())
        n = int(len(vr))
        del vr
        return float(n / max(fps, 1e-6))
    except Exception:
        return float(default)


class MMInfoPrefetchCollator:
    """
    Prefetch stage-1 audio/video decoding inside DataLoader worker processes.

    Requirements / notes:
    - Enable by setting TrainingArguments/GRPOConfig `dataloader_num_workers > 0`.
    - This is process-based prefetch (DataLoader), not threads.
    - Prefetch is best-effort: on failures, we fall back to main-process decoding.
    """

    def __init__(self, enabled: bool, use_audio_in_video: bool):
        self.enabled = bool(enabled)
        self.use_audio_in_video = bool(use_audio_in_video)

        # Keep consistent with GRPOTrainer rollout settings (macros above).
        self.image_factor = VIDEO_IMAGE_FACTOR
        self.num_fast_frames = FAST_MAX_FRAMES
        self.fast_fps = FAST_FPS
        self.fast_video_resolution = FAST_VIDEO_MAX_PIXELS

    def __call__(self, features):
        if not self.enabled:
            return features
        if not isinstance(features, list) or len(features) == 0:
            return features

        out = []
        for feat in features:
            # Do not overwrite if already present (safety)
            if isinstance(feat, dict) and "_prefetch_stage1" in feat:
                out.append(feat)
                continue

            if not isinstance(feat, dict) or "path" not in feat or "prompt" not in feat:
                out.append(feat)
                continue

            video_path = feat["path"]
            prompt = feat["prompt"]

            # Prefer duration from dataset (main_video_duration or total_duration)
            duration = None
            input_duration = feat.get("duration", None)
            if input_duration and input_duration > 0:
                duration = float(input_duration)
            else:
                # Fallback to decord
                try:
                    vr = VideoReader(video_path, ctx=cpu(0))
                    fps = float(vr.get_avg_fps())
                    duration = float(len(vr) / max(fps, 1e-6))
                    del vr
                except Exception:
                    duration = 60.0

            first_stage_video = video_path

            # NOTE: speed video is disabled in trainer; keep it disabled here as well.
            speed_factor = 1.0

            # Build stage-1 conversation and pre-decode multimodal inputs
            try:
                content = [
                    {
                        "type": "video",
                        "video": first_stage_video,
                        "fps": self.fast_fps,
                        "max_pixels": self.fast_video_resolution,
                        "min_pixels": self.fast_video_resolution,
                        "max_frames": self.num_fast_frames,
                    },
                    {"type": "text", "text": _prepend_stage1_action(prompt)},
                ]

                # System prompt text does not affect decoding; keep it simple here.
                messages = [
                    {
                        "role": "system",
                        "content": [{"type": "text", "text": SYSTEM_CORE_PROMPT}],
                    },
                    {"role": "user", "content": content},
                ]

                audios, images, videos, video_kwargs = process_mm_info(
                    [messages],
                    use_audio_in_video=self.use_audio_in_video,
                    return_video_kwargs=True,
                )

                feat["_prefetch_stage1"] = {
                    "ok": True,
                    "duration": duration,
                    "speed_factor": speed_factor,
                    "first_stage_video": first_stage_video,
                    "fast_fps": self.fast_fps,
                    "fast_video_resolution": self.fast_video_resolution,
                    "num_fast_frames": self.num_fast_frames,
                    "mm": (audios, images, videos, video_kwargs),
                }
            except Exception as e:
                # Best-effort: attach error and fall back to main-process decode.
                feat["_prefetch_stage1"] = {
                    "ok": False,
                    "error": str(e),
                }

            out.append(feat)

        return out


# 导入必要的类
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoProcessor,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Qwen2_5_VLForConditionalGeneration,
    Qwen2_5OmniForConditionalGeneration,
    Qwen2_5OmniProcessor,
    Qwen2VLForConditionalGeneration,
    Trainer,
    TrainerCallback,
    is_wandb_available,
)

from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled
from transformers.trainer_utils import seed_worker
from transformers.utils import is_datasets_available, is_peft_available
from trl.data_utils import (
    apply_chat_template,
    is_conversational,
    maybe_apply_chat_template,
)
from trl.extras.profiling import profiling_context, profiling_decorator
from trl.extras.vllm_client import VLLMClient
from trl.import_utils import (
    is_deepspeed_available,
    is_liger_kernel_available,
    is_rich_available,
    is_vllm_available,
)
from trl.models import (
    create_reference_model,
    prepare_deepspeed,
    unwrap_model_for_generation,
)
from trl.trainer.callbacks import SyncRefModelCallback
from trl.trainer.grpo_config import GRPOConfig
from trl.trainer.utils import (
    disable_dropout_in_model,
    generate_model_card,
    get_comet_experiment_url,
    pad,
    print_prompt_completions_sample,
    selective_log_softmax,
)

# from .vision_process import get_video_hw
from .format_utils import (
    check_new_format,
    extract_interval_content,
    extract_answer_content,
    parse_anomaly_answer,
)
from .open_ended_judge import (
    build_open_ended_judge_from_args,
    compute_open_ended_accuracy_reward,
)
from .protocol_health_judge import (
    ProtocolHealthResult,
    assess_protocol_health,
    build_protocol_health_judge_from_args,
)
from .reward_utils import compute_mcq_accuracy_reward, compute_time_iou_reward
from .two_stage_policy import decide_stage2_execution, split_two_stage_rewards
from .utils import (
    iou_1d,
    verify_video_file,
    create_speed_video,
)

try:
    from dataset_protocol import normalize_problem_type
except Exception:  # pragma: no cover
    from open_r1.dataset_protocol import normalize_problem_type
from .monkey_patches import apply_all_patches

# Thinker-only interface exists in newer transformers. Keep a graceful fallback
# so full Omni checkpoints still work on older versions.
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
        # Already registered by the local transformers build.
        pass

# ============================================================================
# Debug helpers
# ============================================================================


def _debug_enabled() -> bool:
    """Return True when DEBUG_MODE is enabled (case-insensitive)."""
    v = str(os.getenv("DEBUG_MODE", "")).strip().lower()
    return v in {"1", "true", "yes", "y", "on"}


def dprint(*args, **kwargs) -> None:
    """Debug print gated by DEBUG_MODE."""
    if _debug_enabled():
        print(*args, **kwargs)


def _is_rank0() -> bool:
    """Best-effort rank0 check; returns True when distributed is unavailable/uninitialized."""
    try:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return torch.distributed.get_rank() == 0
    except Exception:
        pass
    return True


def dprint0(*args, **kwargs) -> None:
    """Debug print gated by DEBUG_MODE and rank0 only (avoid stdout blocking)."""
    if _debug_enabled() and _is_rank0():
        print(*args, **kwargs)


def _rank_for_trace() -> int:
    """Best-effort distributed rank for debug markers."""
    try:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return int(torch.distributed.get_rank())
    except Exception:
        pass
    return 0

def loss_trace(message: str, step: Optional[int] = None) -> None:
    """Trace full-trajectory loss progress when OR_LOSS_TRACE is enabled."""
    if not _env_flag("OR_LOSS_TRACE", default="0"):
        return
    step_text = "unknown" if step is None else str(step)
    print(
        "[LOSS_TRACE] "
        f"rank={_rank_for_trace()} "
        f"global_step={step_text} "
        f"{message}",
        flush=True,
    )


def stage1_trace(message: str, step: Optional[int] = None, sample_id: str = "unknown") -> None:
    """Trace stage-1 prompt construction/generation when OR_STAGE1_TRACE is enabled."""
    if not _env_flag("OR_STAGE1_TRACE", default="0"):
        return
    step_text = "unknown" if step is None else str(step)
    print(
        "[STAGE1_TRACE] "
        f"rank={_rank_for_trace()} "
        f"global_step={step_text} "
        f"sample_id={sample_id} "
        f"{message}",
        flush=True,
    )


def generation_barrier(accelerator, label: str, step: Optional[int] = None) -> None:
    """Optional rank sync around ZeRO-3 generation gather/unwrap.

    Single-node ZeRO-3 generation can hang if some ranks enter/exit the generation
    unwrap context while others are still finishing processor work. Keep this
    opt-in via env so it can be disabled quickly for profiling.
    """
    if not _env_flag("OR_GENERATION_BARRIER", default="0"):
        return
    trace = _env_flag("OR_GENERATION_BARRIER_TRACE", default="0")
    step_text = "unknown" if step is None else str(step)
    rank = _rank_for_trace()
    if trace:
        print(
            "[GEN_BARRIER] "
            f"rank={rank} global_step={step_text} before {label}",
            flush=True,
        )
    try:
        accelerator.wait_for_everyone()
    except Exception:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()
    if trace:
        print(
            "[GEN_BARRIER] "
            f"rank={rank} global_step={step_text} after {label}",
            flush=True,
        )


OMNI_MODEL_TYPES = {"qwen2_5_omni", "qwen2_5_omni_thinker"}


def _load_config_with_omni_fallback(model_id: str):
    """Load config, with thinker-config fallback for custom model_type."""
    try:
        return AutoConfig.from_pretrained(model_id)
    except (ValueError, KeyError):
        if Qwen2_5OmniThinkerConfig is None:
            return None
        try:
            return Qwen2_5OmniThinkerConfig.from_pretrained(model_id)
        except Exception:
            return None


def _is_qwen2_5_omni_model(model_id: str, config: Optional[Any]) -> bool:
    """Detect Qwen2.5-Omni family from model id or config model_type."""
    model_type = getattr(config, "model_type", "")
    return (
        "Qwen2.5-Omni" in model_id
        or "qwen2_5_omni" in model_id.lower()
        or model_type in OMNI_MODEL_TYPES
    )


if is_deepspeed_available():
    import deepspeed

if is_peft_available():
    from peft import PeftConfig, get_peft_model

if is_liger_kernel_available():
    from liger_kernel.chunked_loss import LigerFusedLinearGRPOLoss

if is_wandb_available():
    import wandb

# What we call a reward function is a callable that takes a list of prompts and completions and returns a list of
# rewards. When it's a string, it's a model ID, so it's loaded as a pretrained model.
RewardFunc = Union[str, PreTrainedModel, Callable[[list, list], list[float]]]


def find_assistant_spans(
    input_ids, start_tokens=[151644, 77091, 198], end_token=151645
):
    """
    在 input_ids (Tensor) 中查找所有符合 assistant 模板的 span。
    这个函数的作用是在模型的输入 token 序列中查找所有符合助手回复模板的 span（片段）。它通过识别特定的起始 token 序列和结束 token 来定位助手生成的内容。

    这个函数对GPRO 训练中的作用：
    1. 从完整的对话序列中提取助手生成的内容
    2. 只对助手回复部分计算奖励，避免对提示部分进行不必要的处理
    应该是用来对 multi-turn训练的

    Args:
        input_ids (Tensor): shape (seq_len,)
        start_tokens (list): assistant 内容的起始 token IDs
        end_token (int): assistant 内容的结束 token ID

    Returns:
        List of tuples: [(start_idx, end_idx), ...]
    """
    if not isinstance(input_ids, torch.Tensor):
        raise ValueError("input_ids 必须是 torch.Tensor")

    # Do not scan a CUDA tensor token by token. The previous implementation used
    # torch.equal/.item() inside the loop, which forces thousands of CUDA syncs on
    # long multimodal prompts and can create severe rank skew before ZeRO-3 forward.
    ids = input_ids.detach().cpu().tolist()
    seq_len = len(ids)
    spans = []

    start_tokens = list(start_tokens)
    start_len = len(start_tokens)

    i = 0
    while i <= seq_len - start_len:
        # 检查是否匹配 start_tokens
        if ids[i : i + start_len] == start_tokens:
            # 找到开始位置，继续找结束符
            j = i + start_len
            while j < seq_len:
                if ids[j] == end_token:
                    spans.append(
                        (i + len(start_tokens), j + 1)
                    )  # 包含 j 的下一个位置（切片左闭右开）
                    break
                if j == seq_len - 1:  # imcomplete completion
                    spans.append((i + len(start_tokens), j + 1))
                    break
                j += 1
            # 移动指针到当前 span 后
            i = j + 1
        else:
            i += 1

    return spans


class RepeatRandomSampler(Sampler):
    def __init__(
        self,
        data_source: Sized,
        mini_repeat_count: int,
        batch_size: int = 1,
        repeat_count: int = 1,
        seed: Optional[int] = None,
    ):
        # 初始化各个参数，并创建 PyTorch 随机数生成器。如果提供了种子，则设置随机种子以确保可重现性。
        self.data_source = data_source
        self.mini_repeat_count = mini_repeat_count
        self.batch_size = batch_size
        self.repeat_count = repeat_count
        self.num_samples = len(data_source)
        self.seed = seed
        self.generator = torch.Generator()
        if seed is not None:
            self.generator.manual_seed(seed)

    def __iter__(self):
        # 生成随机排列的索引列表
        indexes = torch.randperm(self.num_samples, generator=self.generator).tolist()
        # 将打乱的索引按批次大小分块
        indexes = [
            indexes[i : i + self.batch_size]
            for i in range(0, len(indexes), self.batch_size)
        ]
        # 移除最后一个不完整的批次
        indexes = [chunk for chunk in indexes if len(chunk) == self.batch_size]

        # 遍历每个批次
        for chunk in indexes:
            # 重复整个批次 repeat_count 次
            for _ in range(self.repeat_count):
                # 遍历批次中的每个索引
                for index in chunk:
                    # 重复每个索引 mini_repeat_count 次
                    for _ in range(self.mini_repeat_count):
                        yield index

    def __len__(self) -> int:
        return self.num_samples * self.mini_repeat_count * self.repeat_count


# torch.nanstd doesn't exist, so we define it here
def nanstd(tensor: torch.Tensor) -> torch.Tensor:
    variance = torch.nanmean(
        (tensor - torch.nanmean(tensor, keepdim=True)) ** 2
    )  # Compute variance ignoring NaNs
    count = torch.sum(~torch.isnan(tensor))  # Count of non-NaN values
    variance *= count / (count - 1)  # Bessel's correction
    return torch.sqrt(variance)


def split_tensor_dict(
    tensor_dict: dict[str, Optional[torch.Tensor]], num_chunks: int
) -> list[dict[str, Optional[torch.Tensor]]]:
    # 使用生成器表达式遍历字典的所有值，找到第一个非 None 的张量
    first_tensor = next(tensor for tensor in tensor_dict.values() if tensor is not None)
    # batch size // chunk size
    chunk_size = first_tensor.shape[0] // num_chunks

    # 遍历每个chunk，对每个张量切片
    return [
        {
            key: tensor[i * chunk_size : (i + 1) * chunk_size]
            if tensor is not None
            else None
            for key, tensor in tensor_dict.items()
        }
        for i in range(num_chunks)
    ]


def nanmin(tensor: torch.Tensor) -> torch.Tensor:
    if torch.isnan(tensor).all():
        return torch.tensor(float("nan"), dtype=tensor.dtype, device=tensor.device)
    return torch.min(tensor[~torch.isnan(tensor)])


def nanmax(tensor: torch.Tensor) -> torch.Tensor:
    if torch.isnan(tensor).all():
        return torch.tensor(float("nan"), dtype=tensor.dtype, device=tensor.device)
    return torch.max(tensor[~torch.isnan(tensor)])


class GRPOTrainer(Trainer):
    """
    GRPO (Group Relative Policy Optimization) trainer implementing the algorithm from DeepSeekMath paper.

    Args:
        model (`Union[str, PreTrainedModel]`): Model to train. Supports:
            - Model ID string (huggingface.co) or local path
            - PreTrainedModel object (causal LMs only)
        reward_funcs (`Union[RewardFunc, list[RewardFunc]]`): Reward function(s). Supports:
            - String: Model ID or path for sequence classification model
            - PreTrainedModel: Sequence classification model
            - Custom function: Takes prompts/completions, returns rewards or None
            - List: Mix of above types
        args (`GRPOConfig`, optional): Training configuration. Defaults to None.
        train_dataset (`Dataset`): Training data with "prompt" column. Supports:
            - Standard: Plain text samples
            - Conversational: Structured messages
        eval_dataset (`Dataset`): Evaluation data with same requirements as train_dataset.
        processing_class (`PreTrainedTokenizerBase`, optional): Data processor with "left" padding.
            Auto-loaded if None. Must have pad_token set.
        reward_processing_classes (`Union[PreTrainedTokenizerBase, list]`, optional):
            Tokenizers for reward models. Auto-loaded if None. Ignored for custom reward functions.
        callbacks (`list[TrainerCallback]`, optional): Custom training loop callbacks.
        optimizers (`tuple[Optimizer, LRScheduler]`, optional): Custom optimizer and scheduler.
            Defaults to AdamW and linear warmup scheduler.
        peft_config (`PeftConfig`, optional): PEFT configuration for model wrapping.
    """

    _tag_names = ["trl", "grpo"]

    def __init__(
        self,
        model: Union[str, PreTrainedModel],
        reward_funcs: Union[RewardFunc, list[RewardFunc]],
        args: Optional[GRPOConfig] = None,
        script_args=None,
        train_dataset: Optional[Union[Dataset, IterableDataset]] = None,
        eval_dataset: Optional[
            Union[Dataset, IterableDataset, dict[str, Union[Dataset, IterableDataset]]]
        ] = None,
        processing_class: Optional[PreTrainedTokenizerBase] = None,
        reward_processing_classes: Optional[
            Union[PreTrainedTokenizerBase, list[PreTrainedTokenizerBase]]
        ] = None,
        callbacks: Optional[list[TrainerCallback]] = None,
        optimizers: tuple[
            Optional[torch.optim.Optimizer], Optional[torch.optim.lr_scheduler.LambdaLR]
        ] = (None, None),
        peft_config: Optional["PeftConfig"] = None,
        attn_implementation: str = "flash_attention_2",
        freeze_vision_modules: Optional[bool] = True,
    ):
        # 应用 monkey patches 以支持 TimeAnchor 功能
        apply_all_patches()

        # Args
        if args is None:
            model_name = model if isinstance(model, str) else model.config._name_or_path
            model_name = model_name.split("/")[-1]
            args = GRPOConfig(f"{model_name}-GRPO")
        # Keep trainer-only fields like `path`/`duration` for DataLoader prefetch.
        args.remove_unused_columns = False

        # Models
        # Trained model
        model_init_kwargs = args.model_init_kwargs or {}
        model_init_kwargs["attn_implementation"] = attn_implementation
        self._is_qwen2_5_omni = False
        self._is_omni_thinker_only = False
        if isinstance(model, str):
            model_id = model
            torch_dtype = model_init_kwargs.get("torch_dtype", torch.bfloat16)
            if isinstance(torch_dtype, torch.dtype) or torch_dtype == "auto":
                model_init_kwargs["torch_dtype"] = torch_dtype
            elif torch_dtype is None:
                model_init_kwargs.pop("torch_dtype", None)
            elif isinstance(torch_dtype, str):  # it's a str, but not "auto"
                torch_dtype = getattr(torch, torch_dtype)
                model_init_kwargs["torch_dtype"] = torch_dtype
            else:
                raise ValueError(
                    "Invalid `torch_dtype` passed to `GRPOConfig`. Expected either 'auto' or a string representing "
                    f"a `torch.dtype` (e.g., 'float32'), but got {torch_dtype}."
                )
            # Disable caching if gradient checkpointing is enabled (not supported)
            model_init_kwargs["use_cache"] = (
                False
                if args.gradient_checkpointing
                else model_init_kwargs.get("use_cache")
            )
            model_config = _load_config_with_omni_fallback(model_id)
            self._is_qwen2_5_omni = _is_qwen2_5_omni_model(model_id, model_config)
            self._is_omni_thinker_only = (
                getattr(model_config, "model_type", "") == "qwen2_5_omni_thinker"
            )

            if "Qwen2-VL" in model_id and not self._is_qwen2_5_omni:
                model = Qwen2VLForConditionalGeneration.from_pretrained(
                    model, **model_init_kwargs
                )
            elif "Qwen2.5-VL" in model_id and not self._is_qwen2_5_omni:
                model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    model, **model_init_kwargs
                )
            elif self._is_qwen2_5_omni:
                omni_model_init_kwargs = model_init_kwargs.copy()
                omni_model_init_kwargs.pop("use_cache", None)

                if (
                    self._is_omni_thinker_only
                    and Qwen2_5OmniThinkerForConditionalGeneration is not None
                ):
                    model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
                        model_id, **omni_model_init_kwargs
                    )
                    print("Qwen2.5-Omni: Loaded thinker-only interface")
                else:
                    if (
                        self._is_omni_thinker_only
                        and Qwen2_5OmniThinkerForConditionalGeneration is None
                    ):
                        print(
                            "Qwen2.5-Omni: Thinker class unavailable, fallback to full interface."
                        )
                    config = model_config
                    if config is None:
                        config = AutoConfig.from_pretrained(model_id)
                    if hasattr(config, "enable_audio_output"):
                        config.enable_audio_output = False

                    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
                        model_id, config=config, **omni_model_init_kwargs
                    )
                    if hasattr(model, "disable_talker"):
                        model.disable_talker()
                    self._is_omni_thinker_only = False
                    print("Qwen2.5-Omni: Loaded full interface and disabled talker")
            else:
                model = AutoModelForCausalLM.from_pretrained(model, **model_init_kwargs)
        else:
            model_id = model.config._name_or_path
            self._is_qwen2_5_omni = _is_qwen2_5_omni_model(model_id, model.config)
            self._is_omni_thinker_only = self._is_qwen2_5_omni and not hasattr(
                model, "thinker"
            )
            if args.model_init_kwargs is not None:
                raise ValueError(
                    "You passed `model_init_kwargs` to the `GRPOConfig`, but your model is already instantiated. "
                    "This argument can only be used when the `model` argument is a string."
                )

        if peft_config is not None:
            if not is_peft_available():
                raise ImportError(
                    "PEFT is required to use `peft_config`. Run `pip install peft`."
                )
            print("Applying LoRA...")

            def find_all_linear_names(model, multimodal_keywords):
                cls = torch.nn.Linear
                lora_module_names = set()
                for name, module in model.named_modules():
                    # LoRA is not applied to the vision modules
                    if any(mm_keyword in name for mm_keyword in multimodal_keywords):
                        continue
                    if isinstance(module, cls):
                        lora_module_names.add(name)
                for m in lora_module_names:  # needed for 16-bit
                    if "embed_tokens" in m:
                        lora_module_names.remove(m)
                return list(lora_module_names)

            target_modules = find_all_linear_names(model, ["visual"])
            peft_config.target_modules = target_modules
            model = get_peft_model(model, peft_config)

        # Freeze vision modules
        if freeze_vision_modules:
            print("Freezing vision modules...")
            for n, p in model.named_parameters():
                if any(keyword in n for keyword in ["visual"]):
                    p.requires_grad = False

        # Reference model
        self.beta = args.beta
        if self.beta == 0.0:
            # If beta is 0.0, the reference model is not needed
            self.ref_model = None
        elif is_deepspeed_zero3_enabled():
            if self._is_qwen2_5_omni:
                omni_model_init_kwargs = model_init_kwargs.copy()
                omni_model_init_kwargs.pop("use_cache", None)

                if (
                    self._is_omni_thinker_only
                    and Qwen2_5OmniThinkerForConditionalGeneration is not None
                ):
                    self.ref_model = (
                        Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
                            model_id, **omni_model_init_kwargs
                        )
                    )
                    print("Qwen2.5-Omni: Reference model loaded thinker-only interface")
                else:
                    config = _load_config_with_omni_fallback(model_id)
                    if config is None:
                        config = AutoConfig.from_pretrained(model_id)
                    if hasattr(config, "enable_audio_output"):
                        config.enable_audio_output = False

                    self.ref_model = (
                        Qwen2_5OmniForConditionalGeneration.from_pretrained(
                            model_id, config=config, **omni_model_init_kwargs
                        )
                    )
                    if hasattr(self.ref_model, "disable_talker"):
                        self.ref_model.disable_talker()
                    print(
                        "Qwen2.5-Omni: Reference model loaded full interface and disabled talker"
                    )
            else:
                self.ref_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    model_id, **model_init_kwargs
                )
        elif is_peft_model(model):
            # If PEFT is used, the reference model is not needed since the adapter can be disabled
            # to revert to the initial model.
            self.ref_model = None
        else:
            # If PEFT configuration is not provided, create a reference model based on the initial model.
            self.ref_model = create_reference_model(model)

        # Disable dropout in the models
        if args.disable_dropout:
            disable_dropout_in_model(model)
            if self.ref_model is not None:
                disable_dropout_in_model(self.ref_model)

        # Processing class
        if processing_class is None:
            if self._is_qwen2_5_omni:
                print("Loading Qwen2.5OmniProcessor...")
                processing_class = Qwen2_5OmniProcessor.from_pretrained(model_id)
                pad_token_id = processing_class.tokenizer.pad_token_id
                processing_class.pad_token_id = pad_token_id
                processing_class.eos_token_id = processing_class.tokenizer.eos_token_id
            elif "Qwen2-VL" in model_id or "Qwen2.5-VL" in model_id:
                processing_class = AutoProcessor.from_pretrained(model_id)
                pad_token_id = processing_class.tokenizer.pad_token_id
                processing_class.pad_token_id = pad_token_id
                processing_class.eos_token_id = processing_class.tokenizer.eos_token_id
            else:
                processing_class = AutoTokenizer.from_pretrained(
                    model.config._name_or_path, padding_side="left"
                )

        # Keep a reference to script_args (for early-stage reward schedules, etc.)
        self.script_args = script_args
        self._open_ended_judge = None
        self._protocol_health_judge = None

        self.use_audio_in_video = (
            script_args.use_audio_in_video if script_args else True
        )

        # Reward functions
        if not isinstance(reward_funcs, list):
            reward_funcs = [reward_funcs]
        self.reward_func_names = []
        for i, reward_func in enumerate(reward_funcs):
            if isinstance(reward_func, str):
                reward_funcs[i] = AutoModelForSequenceClassification.from_pretrained(
                    reward_func, num_labels=1, **model_init_kwargs
                )
            if isinstance(
                reward_funcs[i], nn.Module
            ):  # Use Module over PretrainedModel for compat w/ compiled models
                self.reward_func_names.append(
                    reward_funcs[i].config._name_or_path.split("/")[-1]
                )
            else:
                self.reward_func_names.append(reward_funcs[i].__name__)
        self.reward_funcs = reward_funcs

        # Reward weights
        if args.reward_weights is not None:
            if len(args.reward_weights) != len(reward_funcs):
                raise ValueError(
                    f"Number of reward weights ({len(args.reward_weights)}) must match number of reward "
                    f"functions ({len(reward_funcs)})"
                )
            self.reward_weights = torch.tensor(args.reward_weights, dtype=torch.float32)
        else:
            self.reward_weights = torch.ones(len(reward_funcs), dtype=torch.float32)

        # Reward processing class
        if reward_processing_classes is None:
            reward_processing_classes = [None] * len(reward_funcs)
        elif not isinstance(reward_processing_classes, list):
            reward_processing_classes = [reward_processing_classes]
        else:
            if len(reward_processing_classes) != len(reward_funcs):
                raise ValueError(
                    "The number of reward processing classes must match the number of reward functions."
                )

        for i, (reward_processing_class, reward_func) in enumerate(
            zip(reward_processing_classes, reward_funcs)
        ):
            if isinstance(reward_func, PreTrainedModel):
                if reward_processing_class is None:
                    reward_processing_class = AutoTokenizer.from_pretrained(
                        reward_func.config._name_or_path
                    )
                if reward_processing_class.pad_token_id is None:
                    reward_processing_class.pad_token = (
                        reward_processing_class.eos_token
                    )
                # The reward model computes the reward for the latest non-padded token in the input sequence.
                # So it's important to set the pad token ID to the padding token ID of the processing class.
                reward_func.config.pad_token_id = reward_processing_class.pad_token_id
                reward_processing_classes[i] = reward_processing_class
        self.reward_processing_classes = reward_processing_classes

        # Data collator (optionally prefetch stage-1 audio/video in DataLoader worker processes)
        prefetch_enabled = _env_flag("MMINFO_PREFETCH", default="1") and (
            getattr(args, "dataloader_num_workers", 0) > 0
        )
        data_collator = MMInfoPrefetchCollator(
            enabled=prefetch_enabled, use_audio_in_video=self.use_audio_in_video
        )

        # Training arguments
        self.max_prompt_length = args.max_prompt_length
        self.max_completion_length = (
            args.max_completion_length
        )  # = |o_i| in the GRPO paper
        self.num_generations = args.num_generations  # = G in the GRPO paper
        self.temperature = args.temperature
        self.top_p = args.top_p
        self.top_k = args.top_k
        self.min_p = args.min_p
        self.repetition_penalty = args.repetition_penalty
        self.use_vllm = args.use_vllm
        self.use_liger_loss = args.use_liger_loss
        self.loss_type = args.loss_type
        self.scale_rewards = args.scale_rewards
        self.mask_truncated_completions = args.mask_truncated_completions

        # Datasets
        self.shuffle_dataset = args.shuffle_dataset

        if (
            isinstance(train_dataset, IterableDataset)
            or isinstance(eval_dataset, IterableDataset)
            or (
                isinstance(eval_dataset, dict)
                and any(isinstance(ds, IterableDataset) for ds in eval_dataset.values())
            )
        ):
            # See https://github.com/huggingface/trl/issues/3213
            raise NotImplementedError(
                "Iterable datasets are not yet supported in GRPOTrainer. Please use a standard dataset instead."
            )

        # Multi-step
        self.num_iterations = args.num_iterations  # = 𝜇 in the GRPO paper
        self.epsilon_low = args.epsilon
        self.epsilon_high = (
            args.epsilon_high if args.epsilon_high is not None else args.epsilon
        )
        # Tracks the number of iterations (forward + backward passes), including those within a grad accum cycle
        self._step = 0
        # Buffer the batch to reuse generated outputs across multiple updates. For more details, see
        # `_get_train_sampler` and `_prepare_inputs`.
        # self._buffered_inputs = None
        self._buffered_inputs = [None] * args.gradient_accumulation_steps

        # 屏蔽因缺少 "input_ids" 而导致的 FLOPs 估算警告
        model.warnings_issued["estimate_tokens"] = True

        if self.use_liger_loss:
            if not is_liger_kernel_available():
                raise ImportError(
                    "Liger is required to use `liger_loss` as the GRPO loss. Run `pip install liger-kernel`."
                )
            if is_peft_model(model):
                raise TypeError("Liger loss is not supported with a PEFT model.")

            if self.loss_type != "bnpo":
                raise ValueError(
                    f"The provided loss type (`{self.loss_type}`) is not supported with `use_liger_loss`. Liger loss "
                    "only supports `bnpo` for now."
                )

            self.liger_grpo_loss = LigerFusedLinearGRPOLoss(
                beta=self.beta,
                epsilon_low=self.epsilon_low,
                epsilon_high=self.epsilon_high,
                temperature=self.temperature,
                use_ref_model=self.ref_model is not None,
            )

        super().__init__(
            model=model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            callbacks=callbacks,
            optimizers=optimizers,
        )

        # Initialize the metrics
        self._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
        self._total_train_tokens = 0
        self.log_completions = args.log_completions
        self.print_completions = bool(getattr(args, "print_completions", False))
        self.wandb_log_unique_prompts = args.wandb_log_unique_prompts

        # 配置 WandB 使用 global_step 作为 x 轴
        # 解决问题：默认 x 轴是内部 step 计数器，导致阶梯状图表
        if (
            self.args.report_to
            and "wandb" in self.args.report_to
            and is_wandb_available()
        ):
            if self.accelerator.is_main_process and wandb.run is not None:
                # 定义 global_step 作为主要的 step 指标
                wandb.define_metric("train/global_step")
                # 所有 train/* 指标使用 train/global_step 作为 x 轴
                wandb.define_metric("train/*", step_metric="train/global_step")
                # 所有 eval/* 指标也使用 train/global_step 作为 x 轴
                wandb.define_metric("eval/*", step_metric="train/global_step")
                print("[WandB] Configured global_step as x-axis for all metrics")
        self.num_completions_to_print = args.num_completions_to_print
        # maxlen is set to the total number of forward passes per step. This value of `maxlen` ensures we log only the
        # final optimization step.
        maxlen = (
            self.accelerator.num_processes
            * args.per_device_train_batch_size
            * args.gradient_accumulation_steps
        )
        self._textual_logs = {
            "prompt": deque(maxlen=maxlen),
            "completion": deque(maxlen=maxlen),
            "rewards": defaultdict(lambda: deque(maxlen=maxlen)),
        }

        # Check if the per_device_train/eval_batch_size * num processes can be divided by the number of generations
        num_processes = self.accelerator.num_processes
        global_batch_size = args.per_device_train_batch_size * num_processes
        possible_values = [
            n_gen
            for n_gen in range(2, global_batch_size + 1)
            if (global_batch_size) % n_gen == 0
        ]
        if self.num_generations not in possible_values:
            raise ValueError(
                f"The global train batch size ({num_processes} x {args.per_device_train_batch_size}) must be evenly "
                f"divisible by the number of generations per prompt ({self.num_generations}). Given the current train "
                f"batch size, the valid values for the number of generations are: {possible_values}."
            )
        if self.args.eval_strategy != "no":
            global_batch_size = args.per_device_eval_batch_size * num_processes
            possible_values = [
                n_gen
                for n_gen in range(2, global_batch_size + 1)
                if (global_batch_size) % n_gen == 0
            ]
            if self.num_generations not in possible_values:
                raise ValueError(
                    f"The global eval batch size ({num_processes} x {args.per_device_eval_batch_size}) must be evenly "
                    f"divisible by the number of generations per prompt ({self.num_generations}). Given the current "
                    f"eval batch size, the valid values for the number of generations are: {possible_values}."
                )

        # Ensure each process receives a unique seed to prevent duplicate completions when generating with
        # transformers if num_generations exceeds per_device_train_batch_size. We could skip it if we use vLLM, but
        # it's safer to set it in all cases.
        set_seed(args.seed, device_specific=True)

        if self.use_vllm:
            if not is_vllm_available():
                raise ImportError(
                    "vLLM is not available and `use_vllm` is set to True. Please install vLLM with "
                    "`pip install vllm` to use it."
                )

            if self.accelerator.is_main_process:
                self.vllm_client = VLLMClient(
                    args.vllm_server_host,
                    args.vllm_server_port,
                    connection_timeout=args.vllm_server_timeout,
                )
                self.vllm_client.init_communicator()

            # vLLM specific sampling arguments
            self.guided_decoding_regex = args.vllm_guided_decoding_regex

            self._last_loaded_step = (
                -1
            )  # tag to avoid useless loading during grad accumulation

            # When using vLLM, the main process is responsible for loading the model weights. This can cause process
            # desynchronization and seems to lead to DeepSpeed hanging during initialization. To prevent this, we
            # synchronize all processes after vLLM has been fully initialized.
            self.accelerator.wait_for_everyone()
        else:
            self.generation_config = GenerationConfig(
                max_new_tokens=self.max_completion_length,
                do_sample=True,
                pad_token_id=processing_class.pad_token_id,
                eos_token_id=processing_class.eos_token_id,
                temperature=self.temperature,
                top_p=self.top_p,
                top_k=self.top_k,
                min_p=self.min_p,
                repetition_penalty=self.repetition_penalty,
                cache_implementation=args.cache_implementation,
            )

        # 设置为 False 以保证梯度累积时损失正确缩放
        self.model_accepts_loss_kwargs = False

        # Add tags to the model
        self.model.add_model_tags(self._tag_names)

        if self.ref_model is not None:
            if self.is_deepspeed_enabled:
                self.ref_model = prepare_deepspeed(self.ref_model, self.accelerator)
            else:
                self.ref_model = self.accelerator.prepare_model(
                    self.ref_model, evaluation_mode=True
                )

        if args.sync_ref_model:
            self.add_callback(
                SyncRefModelCallback(
                    ref_model=self.ref_model, accelerator=self.accelerator
                )
            )

        for i, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, PreTrainedModel):
                if self.is_deepspeed_enabled:
                    self.reward_funcs[i] = prepare_deepspeed(
                        reward_func, self.accelerator
                    )
                else:
                    self.reward_funcs[i] = self.accelerator.prepare_model(
                        reward_func, evaluation_mode=True
                    )

    def _get_omni_forward_model(self, model: nn.Module) -> nn.Module:
        """Return the callable module used for Omni forward pass."""
        if self._is_qwen2_5_omni and hasattr(model, "thinker"):
            return model.thinker
        return model

    def _get_open_ended_judge(self):
        if self._open_ended_judge is None:
            self._open_ended_judge = build_open_ended_judge_from_args(self.script_args)
        return self._open_ended_judge

    def _get_protocol_health_judge(self):
        if self._protocol_health_judge is None:
            self._protocol_health_judge = build_protocol_health_judge_from_args(
                self.script_args
            )
        return self._protocol_health_judge

    def _build_model_generate_kwargs(self) -> dict[str, Any]:
        """Build generation kwargs for Omni full vs thinker-only interfaces."""
        generate_kwargs: dict[str, Any] = {
            "generation_config": self.generation_config,
            "use_cache": True,
        }
        if self._is_qwen2_5_omni:
            generate_kwargs["use_audio_in_video"] = self.use_audio_in_video
            if self._is_omni_thinker_only:
                return generate_kwargs
            generate_kwargs["return_audio"] = False
            generate_kwargs["thinker_max_new_tokens"] = int(
                getattr(
                    getattr(self, "script_args", None),
                    "thinker_max_new_tokens",
                    1024,
                )
            )
        return generate_kwargs

    def _set_signature_columns_if_needed(self):
        # 重写为覆盖_signature_columns为training_step所需的输入而不是模型输入
        if self._signature_columns is None:
            self._signature_columns = ["prompt"]

    def _file_sync_should_skip_bad_prompt(self, local_failed: bool, reason: str) -> bool:
        """Single-node rank consensus for bad multimodal samples without NCCL."""
        if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
            return bool(local_failed)

        rank = int(torch.distributed.get_rank())
        world_size = int(torch.distributed.get_world_size())
        seq = int(getattr(self, "_skip_bad_prompt_sync_seq", 0))
        self._skip_bad_prompt_sync_seq = seq + 1

        run_name = os.getenv("WANDB_NAME") or os.getenv("RUN_NAME") or "run"
        run_key = f"{run_name}_{os.getenv('MASTER_PORT', 'noport')}_{os.getppid()}"
        run_key = re.sub(r"[^A-Za-z0-9_.-]+", "_", run_key)
        root = os.getenv("OR_SKIP_BAD_PROMPT_SYNC_DIR", "/tmp/omni_skip_bad_prompt_sync")
        sync_dir = os.path.join(root, run_key)
        os.makedirs(sync_dir, exist_ok=True)

        reason_text = str(reason).replace("\n", "\\n")[:1000]
        path = os.path.join(sync_dir, f"sync_{seq:08d}_rank{rank:05d}.txt")
        tmp_path = f"{path}.tmp.{os.getpid()}"
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(f"{1 if local_failed else 0}\t{reason_text}\n")
        os.replace(tmp_path, path)

        timeout_s = float(os.getenv("OR_SKIP_BAD_PROMPT_SYNC_TIMEOUT_S", "300"))
        deadline = time.monotonic() + timeout_s
        expected = [
            os.path.join(sync_dir, f"sync_{seq:08d}_rank{r:05d}.txt")
            for r in range(world_size)
        ]
        missing = expected
        while True:
            missing = [p for p in expected if not os.path.exists(p)]
            if not missing:
                break
            if time.monotonic() >= deadline:
                missing_ranks = [
                    int(re.search(r"_rank(\d+)\.txt$", p).group(1))
                    for p in missing
                    if re.search(r"_rank(\d+)\.txt$", p)
                ]
                raise TimeoutError(
                    "Timed out waiting for bad-prompt file sync "
                    f"seq={seq} rank={rank} world_size={world_size} "
                    f"missing_ranks={missing_ranks} sync_dir={sync_dir}"
                )
            time.sleep(0.05)

        should_skip = False
        for p in expected:
            try:
                with open(p, "r", encoding="utf-8") as f:
                    should_skip = should_skip or f.readline().startswith("1\t")
            except OSError:
                pass
        return bool(should_skip)

    def _distributed_should_skip_bad_prompt(self, local_failed: bool, reason: str) -> bool:
        if not _env_flag("OR_SKIP_BAD_PROMPT_ON_MM_ERROR", default="0"):
            return False

        backend = os.getenv("OR_SKIP_BAD_PROMPT_SYNC_BACKEND", "file").strip().lower()
        if backend in {"file", "filesystem", "fs"}:
            should_skip = self._file_sync_should_skip_bad_prompt(local_failed, reason)
        elif backend in {"none", "off", "local"}:
            should_skip = False
        else:
            device = self.accelerator.device
            flag = torch.tensor([1 if local_failed else 0], dtype=torch.int32, device=device)
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
            should_skip = bool(flag.item())

        if local_failed:
            print(
                f"[PROMPT_SKIP] rank={_rank_for_trace()} local_failure reason={reason}",
                flush=True,
            )
        elif should_skip:
            print(
                f"[PROMPT_SKIP] rank={_rank_for_trace()} skipping because another rank failed reason={reason}",
                flush=True,
            )
        return should_skip

    def _build_skipped_prompt_inputs(
        self,
        raw_inputs: list[dict[str, Union[torch.Tensor, Any]]],
        reason: str,
    ) -> dict[str, Union[torch.Tensor, Any]]:
        device = self.accelerator.device
        mode = "eval" if self.control.should_evaluate else "train"
        sample = raw_inputs[0] if raw_inputs else {}
        sample_id = sample.get("sample_id") or sample.get("id") or "unknown"
        path = sample.get("path") or "unknown"
        prompt = sample.get("prompt") or sample.get("problem") or ""

        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": SYSTEM_CORE_PROMPT}],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": _prepend_stage1_action(str(prompt)),
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "<answer>SKIPPED_BAD_PROMPT</answer>"}],
            },
        ]

        try:
            text = self.processing_class.apply_chat_template(
                messages,
                add_generation_prompt=False,
            )
            tokenized = self.processing_class(
                text=[text],
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            )
            tokenized = super()._prepare_inputs(tokenized)
            input_ids = tokenized["input_ids"]
            attention_mask = tokenized["attention_mask"]
        except Exception as exc:
            eos_id = getattr(self.processing_class, "eos_token_id", None)
            if eos_id is None and hasattr(self.processing_class, "tokenizer"):
                eos_id = getattr(self.processing_class.tokenizer, "eos_token_id", None)
            token_id = int(eos_id if eos_id is not None else 0)
            print(
                f"[PROMPT_SKIP] failed to tokenize skip placeholder, using raw ids: {exc}",
                flush=True,
            )
            input_ids = torch.tensor([[token_id, token_id]], dtype=torch.long, device=device)
            attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=device)

        response_mask = torch.zeros_like(input_ids, dtype=torch.int32)
        advantages = torch.zeros((input_ids.size(0),), dtype=torch.float32, device=device)
        combined_inputs = {
            "trajectory": {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "response_mask": response_mask,
                "advantages": advantages,
                "old_per_token_logps": None,
                "ref_per_token_logps": None,
                "multimodal_inputs": {},
            },
            "sync_shell_only": False,
            "skipped_prompt": True,
            "skip_reason": reason,
        }
        self._metrics[mode]["skipped_prompt_rate"].append(1.0)
        self._metrics[mode]["skipped_prompt_count"].append(1.0)
        self._metrics[mode]["num_tokens"] = [self.state.num_input_tokens_seen]
        print(
            "[PROMPT_SKIP] "
            f"rank={_rank_for_trace()} "
            f"global_step={self.state.global_step} "
            f"sample_id={sample_id} path={path} reason={reason}",
            flush=True,
        )
        self._buffered_inputs[self._step % self.args.gradient_accumulation_steps] = (
            combined_inputs
        )
        return combined_inputs

    def _get_train_sampler(self, dataset=None) -> Sampler:
        """Returns a sampler that ensures proper data sampling for GRPO training."""
        # Use provided dataset or fall back to self.train_dataset
        if dataset is None:
            dataset = self.train_dataset

        effective_batch_size = (
            self.args.per_device_train_batch_size
            * self.accelerator.num_processes
            * self.args.gradient_accumulation_steps
        )

        return RepeatRandomSampler(
            data_source=dataset,
            mini_repeat_count=self.num_generations,
            batch_size=effective_batch_size // self.num_generations,
            repeat_count=self.num_iterations,
            seed=self.args.seed,
        )

    def _get_eval_sampler(self, eval_dataset=None) -> Sampler:
        """Returns a sampler for evaluation."""
        # Use provided eval_dataset or fall back to self.eval_dataset
        if eval_dataset is None:
            eval_dataset = self.eval_dataset

        return RepeatRandomSampler(
            data_source=eval_dataset,
            mini_repeat_count=self.num_generations,
            seed=self.args.seed,
        )

    @profiling_decorator
    def _get_last_hidden_state(
        self, model, input_ids, attention_mask, logits_to_keep=None
    ):
        """
        Extract the final hidden states used by the Liger loss path.
        """
        # unwrap the model to access the model.model
        unwrapped_model = self.accelerator.unwrap_model(model)
        last_hidden_state = unwrapped_model.model(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state
        last_hidden_state = last_hidden_state[:, :-1, :]  # (B, L-1, H)
        if logits_to_keep is not None:
            last_hidden_state = last_hidden_state[
                :, -logits_to_keep:, :
            ]  # (B, logits_to_keep, H)
        return last_hidden_state

    # Get the per-token log probabilities for the completions for the model and the reference model
    @profiling_decorator
    def _get_per_token_logps(
        self,
        model,
        input_ids,
        attention_mask,
        return_entropy=False,
        **custom_multimodal_inputs,
    ):
        """
        计算每个 token 的对数概率，用于 GRPO 算法中的策略梯度计算
        对于 Qwen2.5-Omni:
        - full 接口调用 model.thinker()
        - thinker-only 接口直接调用 model()

        Args:
            return_entropy: 如果为 True，同时返回每个 token 的熵（用于监控策略探索程度）

        Returns:
            如果 return_entropy=False: per_token_logps (B, L-1)
            如果 return_entropy=True: (per_token_logps, per_token_entropy) 两个 tensor，shape 均为 (B, L-1)
        """
        # -------------------------
        # Minimal markers (for hang localization)
        # -------------------------
        rank = 0
        try:
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                rank = torch.distributed.get_rank()
        except Exception:
            rank = 0

        # Default: markers are OFF (they are very slow).
        # Enable by setting DEBUG_MODE=1 and optionally LOGPS_MARKERS_MAX>0.
        self._logps_marker_count = getattr(self, "_logps_marker_count", 0) + 1
        default_max_markers = "200" if _debug_enabled() else "0"
        max_markers = int(os.getenv("LOGPS_MARKERS_MAX", default_max_markers))
        do_print = (
            _debug_enabled()
            and _is_rank0()
            and (self._logps_marker_count <= max_markers)
        )

        def _m(msg: str) -> None:
            if do_print:
                print(f"[LOGPS][rank{rank}] {msg}", flush=True)

        try:
            _m(f"ENTER input_ids={tuple(input_ids.shape)}")

            # ========== Keep only the PAD-token fix (functional, not debug) ==========
            if self._is_qwen2_5_omni:
                PAD_TOKEN_ID = 151857  # Qwen2.5-Omni 的 PAD token ID
                pad_mask = input_ids == PAD_TOKEN_ID
                if pad_mask.any():
                    non_pad_indices = (~pad_mask).nonzero(as_tuple=True)[1]
                    if len(non_pad_indices) > 0:
                        first_non_pad = non_pad_indices[0].item()
                        last_non_pad = non_pad_indices[-1].item() + 1  # 左闭右开
                        input_ids = input_ids[:, first_non_pad:last_non_pad]
                        attention_mask = torch.ones_like(
                            input_ids, dtype=attention_mask.dtype
                        )

            unwrapped_model = self.accelerator.unwrap_model(model)
            forward_model = self._get_omni_forward_model(unwrapped_model)

            _m(f"BEFORE_FORWARD len={int(input_ids.shape[1])}")
            forward_kwargs = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                **custom_multimodal_inputs,
            }
            if self._is_qwen2_5_omni:
                forward_kwargs["use_audio_in_video"] = self.use_audio_in_video
            logits = forward_model(**forward_kwargs).logits  # (B, L, V)
            _m(f"AFTER_FORWARD logits={tuple(logits.shape)}")
        except Exception as e:
            _m(f"ERROR {type(e).__name__}: {e}")
            raise

        logits = logits[
            :, :-1, :
        ]  # (B, L-1, V), exclude the last logit: it corresponds to the next token pred
        input_ids = input_ids[
            :, 1:
        ]  # (B, L-1), exclude the first input ID since we don't have logits for it
        # Compute the log probabilities for the input tokens. Use a loop to reduce memory peak.
        per_token_logps = []
        per_token_entropy = [] if return_entropy else None
        for logits_row, input_ids_row in zip(logits, input_ids):
            log_probs = logits_row.log_softmax(dim=-1)
            token_log_prob = torch.gather(
                log_probs, dim=1, index=input_ids_row.unsqueeze(1)
            ).squeeze(1)
            per_token_logps.append(token_log_prob)

            # 计算熵: H = -sum(p * log(p))
            # 注意：log_probs 已经是 log softmax 的结果，所以 p = exp(log_probs)
            if return_entropy:
                probs = torch.exp(log_probs)  # (L, V)
                # 熵公式: H = -sum(p * log(p)) = -sum(p * log_probs)
                entropy = -torch.sum(probs * log_probs, dim=-1)  # (L,)
                per_token_entropy.append(entropy)
                del probs

            # 及时清理中间变量
            del log_probs
        del logits
        _maybe_empty_cache()
        # 堆叠为(B, L-1)的tensor
        out = torch.stack(per_token_logps)
        _m(f"EXIT out={tuple(out.shape)}")

        if return_entropy:
            entropy_out = torch.stack(per_token_entropy)
            _m(f"EXIT entropy={tuple(entropy_out.shape)}")
            return out, entropy_out
        return out

    @profiling_decorator
    def _move_model_to_vllm(self):
        # For DeepSpeed ZeRO-3, we need to gather all parameters before operations
        deepspeed_plugin = self.accelerator.state.deepspeed_plugin
        zero_stage_3 = deepspeed_plugin is not None and deepspeed_plugin.zero_stage == 3
        gather_if_zero3 = (
            deepspeed.zero.GatheredParameters if zero_stage_3 else nullcontext
        )

        if is_peft_model(self.model):
            # With PEFT and DeepSpeed ZeRO Stage 3, we must gather the full model at once before merging, as merging
            # adapters in a sharded manner is not supported.
            with gather_if_zero3(list(self.model.parameters())):
                self.model.merge_adapter()

                # Update vLLM weights while parameters are gathered
                for name, param in self.model.named_parameters():
                    # When using PEFT, we need to recover the original parameter name and discard some parameters
                    name = name.removeprefix("base_model.model.").replace(
                        ".base_layer", ""
                    )
                    if self.model.prefix in name:
                        continue
                    # When module to save, remove its prefix and discard the original module
                    if "original_module" in name:
                        continue
                    name = name.replace("modules_to_save.default.", "")

                    if self.accelerator.is_main_process:
                        self.vllm_client.update_named_param(name, param.data)

                # Unmerge adapters while parameters are still gathered
                self.model.unmerge_adapter()
                # Parameters will automatically be repartitioned when exiting the context
        else:
            # For non-PEFT models, simply gather and update each parameter individually.
            for name, param in self.model.named_parameters():
                with gather_if_zero3([param]):
                    if self.accelerator.is_main_process:
                        self.vllm_client.update_named_param(name, param.data)

        # Reset cache on main process
        if self.accelerator.is_main_process:
            self.vllm_client.reset_prefix_cache()

    @profiling_decorator
    def _prepare_inputs(
        self, accumulated_local_batch: dict[str, Union[torch.Tensor, Any]]
    ) -> dict[str, Union[torch.Tensor, Any]]:
        mode = "eval" if self.control.should_evaluate else "train"

        if mode == "train":
            # inputs = self._generate_and_score_completions(accumulated_local_batch)
            if self.state.global_step % self.num_iterations == 0:
                inputs = self._generate_and_score_completions(accumulated_local_batch)
                # self._buffered_inputs[self._step % self.args.gradient_accumulation_steps] = inputs
            else:
                inputs = self._buffered_inputs[
                    self._step % self.args.gradient_accumulation_steps
                ]
        else:
            # In evaluation, there is neither gradient accumulation, nor multiple iterations
            inputs = self._generate_and_score_completions(accumulated_local_batch)
        self._step += 1
        return inputs

    def _generate_and_score_completions(
        self, inputs: list[dict[str, Union[torch.Tensor, Any]]]
    ) -> dict[str, Union[torch.Tensor, Any]]:
        """
        两阶段的生成和评分机制
        1. 第一阶段：模型根据原始视频和问题生成回答或缩放请求
        2. 第二阶段：如果模型请求缩放，则根据缩放后的视频片段再次生成回答
        """
        device = self.accelerator.device
        mode = "eval" if self.control.should_evaluate else "train"
        # Prefix templates 已移除 (数据集已模板化)
        first_stage_prefix = ""
        second_stage_prefix = ""

        # only support bs = 1
        dprint(inputs[0]["path"])
        prompt = inputs[0]["prompt"]
        problem_type = normalize_problem_type(inputs[0].get("problem_type", ""))
        gt = inputs[0]["solution"][len("<answer>") :][: -len("</answer>")]

        zoomin_intervals = inputs[0].get("zoomin_intervals", [])
        dprint(f"[DEBUG] zoomin_intervals: {zoomin_intervals}")

        # Pop prefetch info once (generated in DataLoader workers). It may already contain duration and decoded mm-info.
        prefetch = None
        try:
            prefetch = inputs[0].pop("_prefetch_stage1", None)
        except Exception:
            prefetch = None

        # Prefer duration from dataset (main_video_duration or total_duration) to avoid opening video
        duration = None
        input_duration = inputs[0].get("duration", None)
        if input_duration and input_duration > 0:
            duration = float(input_duration)
        else:
            # Fallback to prefetch info
            if isinstance(prefetch, dict) and prefetch.get("ok") is True:
                try:
                    duration = float(prefetch.get("duration", None))
                except Exception:
                    duration = None
            # Fallback to ffprobe
            if duration is None or not (duration > 0):
                duration = _safe_video_duration_seconds(inputs[0]["path"], default=60.0)

        # 判断是否需要倍速处理（视频时长超过10分钟）
        speed_factor = 1.0
        speed_video_path = None  # 倍速视频路径

        # NOTE: We disable speed-video to keep turn1/turn2 multimodal timeline consistent
        # within a single context (avoid mixing speeded overview with original-time zoom clip).
        if False and duration > 600:  # legacy disabled
            speed_factor = 1.5
            dprint(
                f"Video is long ({duration / 60:.2f} min), applying {speed_factor}x speed factor for first stage"
            )

            # 创建倍速视频，如果失败则直接使用原始视频
            speed_video_path = create_speed_video(
                video_path=inputs[0]["path"],
                speed_factor=speed_factor,
                output_dir="./tmp",
                video_start=0.0,
                video_end=duration,
            )

            if speed_video_path is None:
                dprint(
                    "Failed to create or verify speed video, using original video directly"
                )
                speed_factor = 1.0
                speed_video_path = inputs[0]["path"]  # 直接使用原始视频路径，不设为None
                dprint(f"[FALLBACK] Using original video directly: {speed_video_path}")
                # 验证原始视频是否可用
                if not verify_video_file(speed_video_path):
                    print("Original video is also invalid, skipping this sample")
                    mask_flag = 1.0

        # Fast/Slow 视频处理参数（统一宏定义，避免漂移）
        num_fast_frames = FAST_MAX_FRAMES
        num_slow_frames = SLOW_MAX_FRAMES
        fast_video_resolution = FAST_VIDEO_MAX_PIXELS
        slow_video_resolution = SLOW_VIDEO_MAX_PIXELS

        # 短视频使用更高分辨率
        # if duration < 60:
        #     factor = 2
        # else:
        #     factor = 1

        # 奖励和状态变量
        is_sample = 0.0
        tool_requested = 0.0
        real_second_stage = 0.0
        sync_shell_rate = 0.0
        mask_flag = 0.0
        first_accuracy_reward = 0.0
        second_accuracy_reward = 0.0
        first_time_reward = 0.0

        # 获取视频路径
        video_path = inputs[0]["path"]
        sample_id = inputs[0].get("sample_id") or inputs[0].get("id") or "unknown"

        try:
            # 处理缩放间隔（仅用于第二阶段）
            zoomin_intervals = [
                [int(round(zoomin_interval[0])), int(round(zoomin_interval[1]))]
                for zoomin_interval in zoomin_intervals
            ]
            zoomin_intervals = sorted(zoomin_intervals, key=lambda x: x[0])

            # ========== 第一阶段：使用视频路径，让 process_mm_info 处理音视频 ==========
            # 设计理念：
            # 1. 使用视频路径而不是预处理的 tensor，保留音频信息
            # 2. 通过 fps, max_pixels, max_frames 等参数控制 fast 采样
            # 3. vision_process.py 和 audio_process.py 会自动处理音视频

            # Fast 阶段参数：低分辨率，覆盖全视频
            fast_fps = FAST_FPS

            # 使用倍速视频（如果存在）或原始视频
            first_stage_video = (
                speed_video_path if speed_video_path is not None else inputs[0]["path"]
            )

            content = [
                {
                    "type": "video",
                    "video": first_stage_video,  # 使用倍速视频或原始视频
                    "fps": fast_fps,
                    "max_pixels": fast_video_resolution,
                    "min_pixels": fast_video_resolution,
                    "max_frames": num_fast_frames,
                },
                {"type": "text", "text": _prepend_stage1_action(prompt)},
            ]

            messages = [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": SYSTEM_CORE_PROMPT}],
                },
                {"role": "user", "content": content},
            ]

        except Exception as e:
            print(f"Error in video processing setup: {e}")
            mask_flag = 1.0
            content = [
                {
                    "type": "video",
                    "video": video_path,
                    "fps": 2.0,
                    "max_frames": 4,
                },
                {"type": "text", "text": _prepend_stage1_action(prompt)},
            ]
            messages = [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": SYSTEM_CORE_PROMPT}],
                },
                {"role": "user", "content": content},
            ]
            zoomin_intervals = []

        # 使用 process_mm_info 同时处理音视频
        # 对于 Qwen2.5-Omni，会自动从视频路径中提取音频
        # return_video_kwargs=True 可以获取每个视频的实际采样 fps
        # Try reuse prefetched mm-info from DataLoader worker processes (async prefetch).
        stage1_mm_error = None
        try:
            stage1_trace(
                f"before_process_mm_info path={first_stage_video} duration={duration}",
                step=getattr(self.state, "global_step", None),
                sample_id=str(sample_id),
            )
            if (
                isinstance(prefetch, dict)
                and prefetch.get("ok") is True
                and prefetch.get("first_stage_video") == first_stage_video
                and prefetch.get("fast_fps") == fast_fps
                and prefetch.get("fast_video_resolution") == fast_video_resolution
                and prefetch.get("num_fast_frames") == num_fast_frames
                and isinstance(prefetch.get("mm"), tuple)
                and len(prefetch.get("mm")) == 4
            ):
                audios, images, videos, video_kwargs = prefetch["mm"]
                # Reuse duration/speed_factor computed in worker (optional)
                try:
                    duration = float(prefetch.get("duration", duration))
                    speed_factor = float(prefetch.get("speed_factor", speed_factor))
                except Exception:
                    pass
            else:
                audios, images, videos, video_kwargs = process_mm_info(
                    [messages],
                    use_audio_in_video=self.use_audio_in_video,
                    return_video_kwargs=True,
                )
            stage1_trace(
                "after_process_mm_info "
                f"audios={0 if audios is None else len(audios)} "
                f"images={0 if images is None else len(images)} "
                f"videos={0 if videos is None else len(videos)} "
                f"video_kwargs={video_kwargs}",
                step=getattr(self.state, "global_step", None),
                sample_id=str(sample_id),
            )
        except Exception as e:
            stage1_mm_error = e
            print(f"[ERROR] Failed to process video/audio info: {e}")
            print(f"[ERROR] Video path: {first_stage_video}")

        stage1_skip_reason = (
            f"stage1_mm_error:{type(stage1_mm_error).__name__}:{stage1_mm_error}"
            if stage1_mm_error is not None
            else "stage1_mm_ok"
        )
        if self._distributed_should_skip_bad_prompt(
            stage1_mm_error is not None,
            stage1_skip_reason,
        ):
            try:
                del audios, images, videos, video_kwargs
            except Exception:
                pass
            _maybe_empty_cache()
            return self._build_skipped_prompt_inputs(inputs, stage1_skip_reason)

        if stage1_mm_error is not None:
            mask_flag = 1.0
            # 使用最小化的占位符消息，避免后续处理失败
            content = [{"type": "text", "text": _prepend_stage1_action(prompt)}]
            messages = [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": SYSTEM_CORE_PROMPT}],
                },
                {"role": "user", "content": content},
            ]
            audios, images, videos, video_kwargs = None, None, None, {}
            duration = 0.0  # 重置 duration 以避免后续错误

        # Prefix template 已移除 (数据集已模板化)
        # 在每个回答前加上 prefix，让其根据 prefix 生成回答，促进他们进行 zoom in 的回答
        stage1_trace(
            "before_apply_chat_template",
            step=getattr(self.state, "global_step", None),
            sample_id=str(sample_id),
        )
        prompts_text = [
            self.processing_class.apply_chat_template(
                messages, add_generation_prompt=True
            )
        ]
        stage1_trace(
            "after_apply_chat_template",
            step=getattr(self.state, "global_step", None),
            sample_id=str(sample_id),
        )
        stage1_trace(
            "before_processor",
            step=getattr(self.state, "global_step", None),
            sample_id=str(sample_id),
        )
        prompt_inputs = self.processing_class(
            text=prompts_text,
            audio=audios,
            images=images,
            videos=videos,
            return_tensors="pt",
            padding=True,
            padding_side="left",
            add_special_tokens=False,
            use_audio_in_video=self.use_audio_in_video,
            video_durations=[duration],  # 传递视频时长用于 TimeAnchor
            **video_kwargs,  # 传递视频的 fps 信息
        )
        stage1_trace(
            "after_processor_cpu "
            f"keys={sorted(prompt_inputs.keys())} "
            f"input_shape={tuple(prompt_inputs['input_ids'].shape)}",
            step=getattr(self.state, "global_step", None),
            sample_id=str(sample_id),
        )
        stage1_trace(
            "before_prepare_inputs",
            step=getattr(self.state, "global_step", None),
            sample_id=str(sample_id),
        )
        prompt_inputs = super()._prepare_inputs(prompt_inputs)
        stage1_trace(
            "after_prepare_inputs "
            f"prompt_shape={tuple(prompt_inputs['input_ids'].shape)} "
            f"attention_shape={tuple(prompt_inputs['attention_mask'].shape)}",
            step=getattr(self.state, "global_step", None),
            sample_id=str(sample_id),
        )
        prompt_ids, prompt_mask = (
            prompt_inputs["input_ids"],
            prompt_inputs["attention_mask"],
        )
        dprint(f"First generation - prompt token length: {prompt_ids.size(1)}")

        # Regular generation path
        generation_barrier(
            self.accelerator,
            "stage1_before_unwrap_generation",
            step=getattr(self.state, "global_step", None),
        )
        stage1_trace(
            f"before_unwrap_generation gather_ds3={self.args.ds3_gather_for_generation}",
            step=getattr(self.state, "global_step", None),
            sample_id=str(sample_id),
        )
        with unwrap_model_for_generation(
            self.model_wrapped,
            self.accelerator,
            gather_deepspeed3_params=self.args.ds3_gather_for_generation,
        ) as unwrapped_model:
            stage1_trace(
                "after_unwrap_enter",
                step=getattr(self.state, "global_step", None),
                sample_id=str(sample_id),
            )
            generation_barrier(
                self.accelerator,
                "stage1_after_unwrap_enter",
                step=getattr(self.state, "global_step", None),
            )
            dprint("Qwen2.5-Omni model for training, using it for generation")
            unwrapped_model.eval()
            # print("self.generation_config: ", self.generation_config)
            stage1_trace(
                "before_generate",
                step=getattr(self.state, "global_step", None),
                sample_id=str(sample_id),
            )
            prompt_completion_ids = unwrapped_model.generate(
                **prompt_inputs,
                **self._build_model_generate_kwargs(),
            )
            stage1_trace(
                "after_generate",
                step=getattr(self.state, "global_step", None),
                sample_id=str(sample_id),
            )
            generation_barrier(
                self.accelerator,
                "stage1_after_generate_before_unwrap_exit",
                step=getattr(self.state, "global_step", None),
            )
            unwrapped_model.train()
        generation_barrier(
            self.accelerator,
            "stage1_after_unwrap_exit",
            step=getattr(self.state, "global_step", None),
        )
        stage1_trace(
            "after_unwrap_exit",
            step=getattr(self.state, "global_step", None),
            sample_id=str(sample_id),
        )

        # Compute prompt length and extract completion ids
        prompt_length = prompt_ids.size(1)
        prompt_ids = prompt_completion_ids[:, :prompt_length]
        completion_ids = prompt_completion_ids[:, prompt_length:]

        # 清理生成阶段的显存
        _maybe_empty_cache()
        dprint(
            f"[MEMORY_OPT] First stage generation done, clearing cache. Allocated: {torch.cuda.memory_allocated() / 1e9:.2f}GB"
        )

        # Mask everything after the first EOS token (stage-1)
        is_eos_first = completion_ids == self.processing_class.eos_token_id
        eos_idx = torch.full(
            (is_eos_first.size(0),),
            is_eos_first.size(1),
            dtype=torch.long,
            device=device,
        )
        eos_idx[is_eos_first.any(dim=1)] = is_eos_first.int().argmax(dim=1)[
            is_eos_first.any(dim=1)
        ]
        sequence_indices = torch.arange(is_eos_first.size(1), device=device).expand(
            is_eos_first.size(0), -1
        )
        completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()
        # NOTE: trajectory rewards are computed later

        info = self.processing_class.batch_decode(
            completion_ids, skip_special_tokens=True
        )[0]

        # 检查新格式
        (
            first_format_valid,
            first_format_type,
            first_has_think,
            first_has_interval,
            first_has_answer,
        ) = check_new_format(info)
        first_stage_format_reward = 1.0 if first_format_valid else 0.0

        # ========== 两阶段 rollout 关键设计：真实 stage2 + ZeRO-3 同步壳 ==========
        # - 业务语义：只有第一阶段解析到合法 interval，才进入真实第二阶段。
        # - 工程语义：为了避免 ZeRO-3 下不同 rank 的 multimodal 路径分叉导致 hang，
        #   未请求 zoom 的样本仍允许补一个极短 dummy clip 作为 second-pass 同步壳。
        # - 同步壳只负责对齐执行图，不参与真实 reward、loss 与日志语义。
        #
        # answer_zoomin_intervals 初始化为空，只有成功解析出模型输出的 interval 才会填充；后续可能补 dummy
        answer_zoomin_intervals = []
        model_output_interval = None  # 模型输出的 interval
        model_requested_zoom = False  # 第一阶段是否有效请求 zoom

        # 尝试从模型输出中提取 interval
        if first_has_interval and first_format_valid:
            is_sample = 1.0
            try:
                intervals = extract_interval_content(info)
                if intervals:
                    zoomin_interval = intervals[0]  # 取第一个区间

                    # 如果使用了倍速视频，需要将区间时间换算回正常倍速
                    if speed_factor != 1.0:
                        zoomin_interval = [
                            zoomin_interval[0] / speed_factor,
                            zoomin_interval[1] / speed_factor,
                        ]
                        dprint(
                            f"Converted interval from speed video: {zoomin_interval}"
                        )

                    # 打印模型在第一阶段输出的区间
                    dprint(
                        f"Model requested zoom-in interval in first stage: [{zoomin_interval[0]:.1f}, {zoomin_interval[1]:.1f}] seconds"
                    )

                    # 最大时间间隔为 duration / 2 和 6 分钟（360秒）中的较小值
                    max_time = min(duration / 2, 360)
                    # 检查时间区间是否有效
                    # 1. 开始和结束时间不能为负数
                    # 2. 开始和结束时间不能超过视频时长+1
                    # 3. 缩放时长不能超过最大允许时长
                    # 4. 缩放时长不能小于1 s
                    if (
                        zoomin_interval[0] < 0
                        or zoomin_interval[1] < 0
                        or zoomin_interval[0] > (duration + 1)
                        or zoomin_interval[1] > (duration + 1)
                        or (zoomin_interval[1] - zoomin_interval[0] > max_time)
                        or (zoomin_interval[1] - zoomin_interval[0] < 1)
                    ):
                        raise ValueError(f"zoomin format error: {zoomin_interval}")

                    # 计算新缩放的区间与已有缩放区间的 IoU（交并比）
                    # 如果任何已有区间 iou 大于 0.7，表示重叠过多
                    iou_with_exist_interval = [
                        iou_1d(zoomin_interval, existing_interval)
                        for existing_interval in zoomin_intervals
                    ]
                    if sum([iou > 0.7 for iou in iou_with_exist_interval]) > 0:
                        raise ValueError("overlapping existing zoomin intervals")

                    # 模型输出的 interval 有效，保存它
                    model_output_interval = zoomin_interval
                    answer_zoomin_intervals = [zoomin_interval]
                    model_requested_zoom = True
                    first_time_reward = compute_time_iou_reward(
                        model_output_interval,
                        inputs[0].get("gt_intervals"),
                    )
                    tool_requested = 1.0
                    is_sample = 1.0
                    dprint(
                        f"[DEBUG] Model output valid interval, answer_zoomin_intervals: {answer_zoomin_intervals}"
                    )
                else:
                    first_stage_format_reward = 0.0
                    dprint("[DEBUG] No valid interval found in model output")
            except Exception as e:
                dprint(f"[DEBUG] Error extracting interval: {e}")
                first_stage_format_reward = 0.0
        else:
            # 注意：进入该分支并不一定代表“没有 interval”。
            # 条件是 `first_has_interval and first_format_valid`，因此也可能是：
            # - 有 interval，但整体格式不满足 check_new_format 的严格要求（例如缺少 </think>、tag 嵌套等）
            if first_has_interval and (not first_format_valid):
                dprint(
                    "[DEBUG] First stage has <interval> but format is invalid; treating as non-zoom path"
                )
            else:
                dprint("[DEBUG] Model did not output <interval> tag in first stage")

            # 模型没有被识别为有效 interval 请求，尝试提取答案
            if (
                first_has_answer
                and first_format_valid
                and first_format_type == "answer"
            ):
                try:
                    answer_content_text = extract_answer_content(info)
                    if problem_type == "multiple_choice":
                        first_accuracy_reward = compute_mcq_accuracy_reward(
                            answer_content_text,
                            inputs[0].get("correct_answer", gt),
                        )
                    elif problem_type == "anomaly_detection":
                        parsed = parse_anomaly_answer(answer_content_text)
                        if parsed is None:
                            first_accuracy_reward = 0.0
                        else:
                            pred_type, pred_interval = parsed
                            gt_type = str(inputs[0].get("anomaly_type", "")).strip()
                            gt_interval = [
                                float(inputs[0].get("anomaly_start_time", 0.0)),
                                float(inputs[0].get("anomaly_end_time", 0.0)),
                            ]
                            type_reward = 0.5 if pred_type == gt_type else 0.0
                            interval_reward = float(iou_1d(pred_interval, gt_interval))
                            first_accuracy_reward = type_reward + interval_reward
                    elif problem_type == "open_ended":
                        first_accuracy_reward = compute_open_ended_accuracy_reward(
                            predicted_answer=answer_content_text,
                            correct_answer=str(inputs[0].get("correct_answer") or gt),
                            problem=str(inputs[0].get("problem") or prompt),
                            judge=self._get_open_ended_judge(),
                        )
                    else:
                        first_accuracy_reward = (
                            1.0
                            if answer_content_text.lower().strip() == gt.lower().strip()
                            else 0.0
                        )
                except Exception:
                    first_accuracy_reward = 0.0
            elif first_has_answer and (not first_format_valid):
                # 有 <answer> 但整体格式不合法（例如缺少 <think> 或有额外文本）
                first_accuracy_reward = 0.0

        dprint("===结束第一阶段=====")

        # 总是打印第一阶段的 zoom in 信息（不受 DEBUG_MODE 控制）
        if _is_rank0():
            if model_requested_zoom and model_output_interval is not None:
                print(
                    f"[FIRST_STAGE] Zoom-in requested: YES, interval=[{model_output_interval[0]:.1f}, {model_output_interval[1]:.1f}] seconds"
                )
            else:
                print("[FIRST_STAGE] Zoom-in requested: NO")

        reuse_stage1_mm_in_stage2 = (
            str(os.getenv("OR_REUSE_STAGE1_MM_IN_STAGE2", "1")).strip().lower()
            in {"1", "true", "yes", "y", "on"}
        )
        stage1_audios_for_stage2 = (
            audios if reuse_stage1_mm_in_stage2 and "audios" in locals() else None
        )
        stage1_videos_for_stage2 = (
            videos if reuse_stage1_mm_in_stage2 and "videos" in locals() else None
        )
        stage1_video_kwargs_for_stage2 = (
            video_kwargs
            if reuse_stage1_mm_in_stage2 and "video_kwargs" in locals()
            else {}
        )

        # 清理第一阶段的临时变量，释放显存（使用 try-except 防止变量未定义的情况）
        try:
            del audios, images, videos, video_kwargs
        except NameError:
            pass
        _maybe_empty_cache()
        dprint(
            f"[MEMORY_OPT] After first stage cleanup. Allocated: {torch.cuda.memory_allocated() / 1e9:.2f}GB"
        )

        # 真实业务语义上，只有模型输出合法 interval 才进入第二阶段。
        # 但工程上仍保留一个 dummy second-pass 作为 ZeRO-3 同步壳，避免不同 rank 的 multimodal
        # 路径完全分叉导致 hang。
        second_stage_execution = decide_stage2_execution(model_requested_zoom)
        real_second_stage = 1.0 if second_stage_execution.run_real_stage2 else 0.0
        sync_shell_only = (
            second_stage_execution.run_sync_shell
            and not second_stage_execution.run_real_stage2
        )
        sync_shell_rate = 1.0 if sync_shell_only else 0.0

        if second_stage_execution.run_sync_shell and len(answer_zoomin_intervals) == 0:
            dummy_end = 1.0 if duration and duration > 0 else 0.1
            # dummy 只为同步 multimodal 路径；尽量短，降低成本
            answer_zoomin_intervals = [[0.0, float(min(duration, dummy_end))]]
            dprint(f"[DEBUG] Filled dummy zoom interval: {answer_zoomin_intervals[0]}")

        dprint(
            "Processing second stage. real_stage2=%s sync_shell_only=%s interval=%s"
            % (
                second_stage_execution.run_real_stage2,
                sync_shell_only,
                answer_zoomin_intervals[0],
            )
        )

        # ========== 第二阶段：使用视频路径和时间区间参数处理 zoom-in ==========
        # 设计理念：
        # 1. 使用视频路径 + video_start/video_end 参数来选择时间区间
        # 2. Slow 阶段使用高分辨率和高帧率
        # 3. vision_process.py 和 audio_process.py 会自动处理对应区间的音视频

        # Slow 阶段参数：高分辨率
        slow_fps = SLOW_FPS  # Stage2 默认 2fps

        # Stage2 runtime policy:
        # - Default: tensor zoom clip. Decode the zoom video into a tensor before
        #   building stage-2 messages, and attach audio explicitly when needed.
        #   This keeps all ranks on the same tensor-based path and avoids mixing
        #   reused tensor videos with path+time videos inside the processor.
        # - Set OR_STAGE2_FORCE_TENSOR_ZOOM=0 to allow the legacy passthrough path
        #   for <=60s clips.
        stage2_policy_mode = "passthrough"
        stage2_effective_fps = float(slow_fps)
        stage2_audio_len = 0.0
        stage2_runtime_audio = None

        # 构建第二阶段的 content (trajectory mode): user2 only provides zoom clip (slow)
        answer_content = []

        # 固定 1 个 zoom slot：总是添加 1 个 zoom-in 片段（可能是 dummy）
        stage2_build_error = None
        try:
            interval = answer_zoomin_intervals[0]
            interval_start = max(0.0, float(interval[0]))
            interval_end = min(float(duration), float(interval[1]))

            # 确保区间有效：开始时间必须小于结束时间，且区间长度至少为0.1秒
            if interval_start >= interval_end:
                interval_start = 0.0
                interval_end = min(float(duration), 0.1)
                if interval_end <= interval_start:
                    interval_end = interval_start + 0.1

            if interval_end - interval_start < 0.1:
                interval_end = min(float(duration), interval_start + 0.1)
                if interval_end <= interval_start:
                    interval_end = interval_start + 0.1

            clip_len = max(0.0, float(interval_end - interval_start))
            stage2_audio_len = clip_len
            force_tensor_zoom = _env_flag("OR_STAGE2_FORCE_TENSOR_ZOOM", "1")

            answer_content.append(
                {
                    "type": "text",
                    "text": _append_stage2_action(
                        f"Zoom-in video clip [{interval_start:.1f}, {interval_end:.1f}] seconds:"
                    ),
                }
            )

            if force_tensor_zoom or clip_len > 60.0:
                stage2_policy_mode = (
                    "runtime_tensor_audio"
                    if self.use_audio_in_video
                    else "runtime_tensor_video"
                )

                pre_stage2_message = [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "video",
                                "video": video_path,
                                "video_start": interval_start,
                                "video_end": interval_end,
                                "fps": slow_fps,
                                "max_pixels": slow_video_resolution,
                                "min_pixels": slow_video_resolution,
                                "max_frames": num_slow_frames,
                            }
                        ],
                    }
                ]
                _, _, pre_stage2_videos, pre_stage2_video_kwargs = process_mm_info(
                    pre_stage2_message,
                    use_audio_in_video=False,
                    return_video_kwargs=True,
                )
                if pre_stage2_videos is None or len(pre_stage2_videos) == 0:
                    raise RuntimeError("runtime stage2 preprocess returned no video tensor")

                fps_val = pre_stage2_video_kwargs.get("fps", slow_fps)
                if isinstance(fps_val, list):
                    stage2_effective_fps = float(fps_val[0]) if fps_val else float(slow_fps)
                else:
                    stage2_effective_fps = float(fps_val)

                if self.use_audio_in_video:
                    stage2_audio_end = min(float(interval_end), float(interval_start) + 60.0)
                    stage2_audio_len = max(0.0, float(stage2_audio_end - interval_start))
                    audio_extract_messages = [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "audio",
                                    "audio": video_path,
                                    "audio_start": float(interval_start),
                                    "audio_end": float(stage2_audio_end),
                                }
                            ],
                        }
                    ]
                    stage2_audios_only, _, _ = process_mm_info(
                        audio_extract_messages,
                        use_audio_in_video=False,
                    )
                    if stage2_audios_only is None or len(stage2_audios_only) == 0:
                        raise RuntimeError(
                            "runtime stage2 audio extraction returned no audio waveform"
                        )
                    stage2_runtime_audio = stage2_audios_only[0]

                answer_content.append(
                    {
                        "type": "video",
                        "video": pre_stage2_videos[0],
                        "fps": float(stage2_effective_fps),
                        "max_frames": num_slow_frames,
                    }
                )
            else:
                answer_content.append(
                    {
                        "type": "video",
                        "video": video_path,
                        "video_start": interval_start,
                        "video_end": interval_end,
                        "fps": slow_fps,
                        "max_pixels": slow_video_resolution,
                        "min_pixels": slow_video_resolution,
                        "max_frames": num_slow_frames,
                    }
                )
                stage2_effective_fps = float(slow_fps)

            dprint(
                "[STAGE2_POLICY] mode=%s clip_len=%.2fs audio_len=%.2fs effective_fps=%.3f"
                % (
                    stage2_policy_mode,
                    clip_len,
                    stage2_audio_len,
                    stage2_effective_fps,
                )
            )
        except Exception as e:
            stage2_build_error = e
            print(f"[ERROR] Failed to construct fixed zoom slot content: {e}", flush=True)

        stage2_build_skip_reason = (
            f"stage2_build_error:{type(stage2_build_error).__name__}:{stage2_build_error}"
            if stage2_build_error is not None
            else "stage2_build_ok"
        )
        if self._distributed_should_skip_bad_prompt(
            stage2_build_error is not None,
            stage2_build_skip_reason,
        ):
            try:
                del pre_stage2_videos, pre_stage2_video_kwargs, stage2_audios_only
            except Exception:
                pass
            _maybe_empty_cache()
            return self._build_skipped_prompt_inputs(inputs, stage2_build_skip_reason)
        if stage2_build_error is not None:
            raise RuntimeError(
                f"Failed to construct fixed zoom slot content: {stage2_build_error}"
            ) from stage2_build_error

        stage2_trace_enabled = (
            str(os.getenv("OR_STAGE2_TRACE", "0")).strip().lower()
            in {"1", "true", "yes", "y", "on"}
        )

        def stage2_trace(message: str) -> None:
            if not stage2_trace_enabled:
                return
            try:
                trace_rank = getattr(self.accelerator, "process_index", 0)
                sample_id = inputs[0].get("sample_id") or inputs[0].get("id") or "unknown"
                print(
                    "[STAGE2_TRACE] "
                    f"rank={trace_rank} "
                    f"global_step={self.state.global_step} "
                    f"sample_id={sample_id} "
                    f"{message}",
                    flush=True,
                )
            except Exception:
                pass

        # Multi-turn: reuse turn1 (user video+prompt) + assistant1 output as context,
        # then append a new user turn that only provides the zoom clip.
        #
        # Stage2 used to pass the original video path again in turn1, so process_mm_info
        # decoded the full original video/audio a second time before decoding the zoom
        # clip. Long CG-Bench videos can spend minutes in librosa/audioread here on 8
        # local ranks. Reuse the already decoded stage1 tensors for turn1 and only
        # decode the new zoom slot.
        stage1_context_content = content
        reused_stage1_mm_in_stage2 = False
        if reuse_stage1_mm_in_stage2:
            try:
                if (
                    stage1_videos_for_stage2 is not None
                    and len(stage1_videos_for_stage2) > 0
                ):
                    stage1_video = stage1_videos_for_stage2[0]
                    stage1_fps = fast_fps
                    if isinstance(stage1_video_kwargs_for_stage2, dict):
                        fps_values = stage1_video_kwargs_for_stage2.get("fps")
                        if isinstance(fps_values, list) and fps_values:
                            stage1_fps = float(fps_values[0])
                        elif fps_values is not None and not isinstance(fps_values, list):
                            stage1_fps = float(fps_values)

                    stage1_context_content = []
                    for ele in content:
                        if isinstance(ele, dict) and ele.get("type") == "video":
                            reused_ele = dict(ele)
                            reused_ele["video"] = stage1_video
                            reused_ele["fps"] = stage1_fps
                            stage1_context_content.append(reused_ele)
                            reused_stage1_mm_in_stage2 = True
                        else:
                            stage1_context_content.append(copy.deepcopy(ele))
            except Exception as e:
                stage2_trace(f"stage1_mm_reuse_failed error={type(e).__name__}:{e}")
                stage1_context_content = content
                reused_stage1_mm_in_stage2 = False

        stage2_trace(
            "messages_built "
            f"reuse_stage1_mm={reused_stage1_mm_in_stage2} "
            f"policy={stage2_policy_mode} "
            f"interval=[{interval_start:.1f},{interval_end:.1f}] "
            f"clip_len={max(0.0, interval_end - interval_start):.1f} "
            f"video_path={video_path}"
        )

        answer_messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": SYSTEM_CORE_PROMPT}],
            },
            {"role": "user", "content": stage1_context_content},
            # Prefix template 已移除 (数据集已模板化)
            {
                "role": "assistant",
                "content": [{"type": "text", "text": info}],
            },
            {"role": "user", "content": answer_content},
        ]

        stage2_runtime_error = None
        try:
            # 处理第二阶段输入并生成回答
            # 使用 process_mm_info 同时处理音视频
            # vision_process.py 会根据 video_start/video_end 提取对应的视频帧
            # audio_process.py 会根据 video_start/video_end 提取对应的音频

            stage2_trace("before_process_mm_info")
            answer_audios, answer_images, answer_videos, answer_video_kwargs = (
                process_mm_info(
                    [answer_messages],
                    use_audio_in_video=self.use_audio_in_video,
                    return_video_kwargs=True,
                )
            )
            if (
                reused_stage1_mm_in_stage2
                and self.use_audio_in_video
                and stage1_audios_for_stage2 is not None
            ):
                stage1_audios = (
                    list(stage1_audios_for_stage2)
                    if isinstance(stage1_audios_for_stage2, (list, tuple))
                    else [stage1_audios_for_stage2]
                )
                stage2_audios = (
                    []
                    if answer_audios is None
                    else list(answer_audios)
                    if isinstance(answer_audios, (list, tuple))
                    else [answer_audios]
                )
                answer_audios = stage1_audios + stage2_audios
            if stage2_runtime_audio is not None:
                if answer_audios is None:
                    answer_audios = []
                else:
                    answer_audios = list(answer_audios)
                answer_audios.append(stage2_runtime_audio)
            stage2_trace(
                "after_process_mm_info "
                f"audios={0 if answer_audios is None else len(answer_audios)} "
                f"images={0 if answer_images is None else len(answer_images)} "
                f"videos={0 if answer_videos is None else len(answer_videos)} "
                f"video_kwargs={answer_video_kwargs}"
            )

            stage2_trace("before_apply_chat_template")
            answer_prompts_text = [
                self.processing_class.apply_chat_template(
                    answer_messages, add_generation_prompt=True
                )
            ]
            stage2_trace("after_apply_chat_template")

            # 计算每个视频的时长：第一个是完整视频，后面是 zoom-in 片段
            # 第二阶段包含：1个完整视频 + N个zoom-in片段（如果有的话）
            stage2_trace("before_video_durations")
            answer_video_durations = [duration]  # 完整视频时长
            # 固定 1 个 zoom slot
            interval = answer_zoomin_intervals[0]
            interval_start = max(0.0, float(interval[0]))
            interval_end = min(float(duration), float(interval[1]))
            if interval_start < interval_end:
                answer_video_durations.append(interval_end - interval_start)
            stage2_trace(
                "after_video_durations "
                f"durations={answer_video_durations}"
            )

            stage2_trace("before_processor")
            answer_prompt_inputs = self.processing_class(
                text=answer_prompts_text,
                audio=answer_audios,
                images=answer_images,
                videos=answer_videos,
                return_tensors="pt",
                padding=True,
                padding_side="left",
                add_special_tokens=False,
                use_audio_in_video=self.use_audio_in_video,
                video_durations=answer_video_durations,
                **answer_video_kwargs,
            )
            answer_prompt_inputs = super()._prepare_inputs(answer_prompt_inputs)
            stage2_trace(
                "after_processor "
                f"prompt_shape={tuple(answer_prompt_inputs['input_ids'].shape)}"
            )
            dprint("[DEBUG] Second stage already prepare_inputs")
            # NOTE: trajectory mode does not use the standalone second-stage prompt mask anymore.
            answer_prompt_ids, _answer_prompt_mask = (
                answer_prompt_inputs["input_ids"],
                answer_prompt_inputs["attention_mask"],
            )
            dprint(
                f"Second generation - prompt token length: {answer_prompt_ids.size(1)}"
            )

            stage2_trace(
                f"before_unwrap_generation gather_ds3={self.args.ds3_gather_for_generation}"
            )
            generation_barrier(
                self.accelerator,
                "stage2_before_unwrap_generation",
                step=getattr(self.state, "global_step", None),
            )
            with unwrap_model_for_generation(
                self.model_wrapped,
                self.accelerator,
                gather_deepspeed3_params=self.args.ds3_gather_for_generation,
            ) as unwrapped_model:
                stage2_trace("after_unwrap_enter")
                generation_barrier(
                    self.accelerator,
                    "stage2_after_unwrap_enter",
                    step=getattr(self.state, "global_step", None),
                )
                dprint("[DEBUG] Second Stage begin to generate")
                unwrapped_model.eval()
                # print("self.generation_config: ", self.generation_config)
                stage2_trace("before_generate")
                answer_prompt_completion_ids = unwrapped_model.generate(
                    **answer_prompt_inputs,
                    **self._build_model_generate_kwargs(),
                )
                stage2_trace("after_generate")
                generation_barrier(
                    self.accelerator,
                    "stage2_after_generate_before_unwrap_exit",
                    step=getattr(self.state, "global_step", None),
                )
                unwrapped_model.train()
            stage2_trace("after_unwrap_exit")
            generation_barrier(
                self.accelerator,
                "stage2_after_unwrap_exit",
                step=getattr(self.state, "global_step", None),
            )

            # Compute prompt length and extract completion ids
            answer_prompt_length = answer_prompt_ids.size(1)
            answer_prompt_ids = answer_prompt_completion_ids[:, :answer_prompt_length]
            answer_completion_ids = answer_prompt_completion_ids[
                :, answer_prompt_length:
            ]

            # Mask everything after the first EOS token
            # Mask everything after the first EOS token (stage-2)
            is_eos_second = answer_completion_ids == self.processing_class.eos_token_id
            eos_idx = torch.full(
                (is_eos_second.size(0),),
                is_eos_second.size(1),
                dtype=torch.long,
                device=device,
            )
            eos_idx[is_eos_second.any(dim=1)] = is_eos_second.int().argmax(dim=1)[
                is_eos_second.any(dim=1)
            ]
            sequence_indices = torch.arange(
                is_eos_second.size(1), device=device
            ).expand(is_eos_second.size(0), -1)
            answer_completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()
            answer_completion_valid_mask = answer_completion_mask.clone()
            answer_info = self.processing_class.batch_decode(
                answer_completion_ids, skip_special_tokens=True
            )[0]
            if not second_stage_execution.run_real_stage2:
                dprint(
                    f"[SYNC_SHELL] second stage output ignored for reward/loss:\n{answer_info}"
                )

            # 清理第二阶段生成的临时变量（我们需要复用这些 mm inputs 来 tokenize 全轨迹；稍后再清理）

            # 检查第二阶段新格式
            (
                answer_format_valid,
                answer_format_type,
                answer_has_think,
                answer_has_interval,
                answer_has_answer,
            ) = check_new_format(answer_info)
            second_stage_format_reward = (
                1.0
                if (
                    second_stage_execution.run_real_stage2
                    and answer_format_valid
                    and answer_format_type == "answer"
                )
                else 0.0
            )

            if (
                second_stage_execution.run_real_stage2
                and answer_has_answer
                and answer_format_valid
                and answer_format_type == "answer"
            ):
                try:
                    answer_content_extracted = extract_answer_content(answer_info)
                    if problem_type == "multiple_choice":
                        second_accuracy_reward = compute_mcq_accuracy_reward(
                            answer_content_extracted,
                            inputs[0].get("correct_answer", gt),
                        )
                    elif problem_type == "anomaly_detection":
                        parsed = parse_anomaly_answer(answer_content_extracted)
                        if parsed is None:
                            second_accuracy_reward = 0.0
                        else:
                            pred_type, pred_interval = parsed
                            gt_type = str(inputs[0].get("anomaly_type", "")).strip()
                            gt_interval = [
                                float(inputs[0].get("anomaly_start_time", 0.0)),
                                float(inputs[0].get("anomaly_end_time", 0.0)),
                            ]
                            type_reward = 0.5 if pred_type == gt_type else 0.0
                            interval_reward = float(iou_1d(pred_interval, gt_interval))
                            second_accuracy_reward = type_reward + interval_reward
                    elif problem_type == "open_ended":
                        second_accuracy_reward = compute_open_ended_accuracy_reward(
                            predicted_answer=answer_content_extracted,
                            correct_answer=str(inputs[0].get("correct_answer") or gt),
                            problem=str(inputs[0].get("problem") or prompt),
                            judge=self._get_open_ended_judge(),
                        )
                    else:
                        second_accuracy_reward = (
                            1.0
                            if answer_content_extracted.lower().strip()
                            == gt.lower().strip()
                            else 0.0
                        )
                except Exception:
                    second_accuracy_reward = 0.0
            else:
                second_accuracy_reward = 0.0

        except Exception as e:
            stage2_runtime_error = e
            print(f"Error occurs in 2nd stage processing: {e}")
            import traceback

            traceback.print_exc()
            second_accuracy_reward = 0.0
            second_stage_format_reward = 0.0

        stage2_runtime_skip_reason = (
            f"stage2_runtime_error:{type(stage2_runtime_error).__name__}:{stage2_runtime_error}"
            if stage2_runtime_error is not None
            else "stage2_runtime_ok"
        )
        if self._distributed_should_skip_bad_prompt(
            stage2_runtime_error is not None,
            stage2_runtime_skip_reason,
        ):
            try:
                del answer_audios, answer_images, answer_videos, answer_video_kwargs
            except Exception:
                pass
            _maybe_empty_cache()
            return self._build_skipped_prompt_inputs(inputs, stage2_runtime_skip_reason)
        if stage2_runtime_error is not None:
            raise stage2_runtime_error

        protocol_health_result = ProtocolHealthResult()
        protocol_health_gate_enabled = bool(
            getattr(self.script_args, "protocol_health_gate", False)
        )
        if protocol_health_gate_enabled:
            llm_judge = (
                self._get_protocol_health_judge()
                if bool(getattr(self.script_args, "protocol_health_use_llm", False))
                else None
            )
            protocol_health_result = assess_protocol_health(
                stage1_text=info,
                stage2_text=answer_info if second_stage_execution.run_real_stage2 else None,
                expect_stage2=second_stage_execution.run_real_stage2,
                stage1_format_valid=first_stage_format_reward > 0.0,
                stage2_format_valid=second_stage_format_reward > 0.0,
                llm_judge=llm_judge,
            )
            if protocol_health_result.should_zero_rewards():
                first_accuracy_reward = 0.0
                second_accuracy_reward = 0.0
                first_time_reward = 0.0
                first_stage_format_reward = 0.0
                second_stage_format_reward = 0.0

        if mask_flag:
            first_accuracy_reward = 0.0
            second_accuracy_reward = 0.0
            first_time_reward = 0.0
            first_stage_format_reward = 0.0
            second_stage_format_reward = 0.0

        if first_stage_format_reward == 0:
            first_accuracy_reward = 0.0

        if second_stage_format_reward == 0:
            second_accuracy_reward = 0.0

        # Concatenate prompt_mask with completion_mask for logit computation
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)  # (B, P+C)

        if mask_flag:
            completion_mask[:] = 0
            answer_completion_mask[:] = 0
        elif sync_shell_only:
            answer_completion_mask[:] = 0

        # Get the multimodal inputs
        # 添加音频相关的关键字以支持 Qwen2.5-Omni
        multimodal_keywords = [
            "pixel_values",
            "image_grid_thw",
            "pixel_values_videos",
            "video_grid_thw",
            "video_second_per_grid",  # 视频时间信息，get_rope_index 需要
            "input_features",
            "feature_attention_mask",  # 音频相关关键字
            "audio_feature_lens",  # 音频特征长度
        ]
        # NOTE (performance): in trajectory mode, we compute old/ref logps ONCE on the full multi-turn sequence
        # later (`old_per_token_logps_full` / `ref_per_token_logps_full`). The per-stage logps/ref-logps computation
        # block (turn1/turn2) is redundant and can cost multiple extra full forwards per step.

        first_rewards_per_func = torch.zeros(
            len(inputs), len(self.reward_funcs), device=device
        )
        second_rewards_per_func = torch.zeros(
            len(inputs), len(self.reward_funcs), device=device
        )
        reward_split = split_two_stage_rewards(
            model_requested_zoom=second_stage_execution.run_real_stage2,
            first_accuracy_reward=first_accuracy_reward,
            first_format_reward=first_stage_format_reward,
            second_accuracy_reward=second_accuracy_reward,
            second_format_reward=second_stage_format_reward,
            first_time_reward=first_time_reward,
        )

        for i, (reward_func, reward_processing_class, reward_func_name) in enumerate(
            zip(
                self.reward_funcs,
                self.reward_processing_classes,
                self.reward_func_names,
            )
        ):
            if reward_func_name == "accuracy_reward":
                output_reward_func = [reward_split.first_accuracy_reward]
            elif reward_func_name == "format_reward":
                output_reward_func = [reward_split.first_format_reward]
            elif reward_func_name == "tool_reward":
                output_reward_func = [reward_split.first_tool_reward]
            elif reward_func_name == "time_reward":
                output_reward_func = [reward_split.first_time_reward]
            else:
                output_reward_func = [0.0]

            first_rewards_per_func[:, i] = torch.tensor(
                output_reward_func, dtype=torch.float32, device=device
            )

            if reward_func_name == "accuracy_reward":
                output_reward_func = [reward_split.second_accuracy_reward]
            elif reward_func_name == "format_reward":
                output_reward_func = [reward_split.second_format_reward]
            elif reward_func_name == "tool_reward":
                output_reward_func = [reward_split.second_tool_reward]
            elif reward_func_name == "time_reward":
                output_reward_func = [reward_split.second_time_reward]
            else:
                output_reward_func = [0.0]

            second_rewards_per_func[:, i] = torch.tensor(
                output_reward_func, dtype=torch.float32, device=device
            )

        # ===========================
        # Outcome-level reward (trajectory-level)
        # - We aggregate reward at the end of the completion (scalar per sampled trajectory).
        # - If the 2nd stage is sync-only (masked out from loss), its reward must NOT affect the outcome reward.
        #   Otherwise we'd leak "untrainable" rewards into the advantage signal.
        # ===========================
        if mask_flag:
            second_rewards_per_func[:] = 0.0

        # Gather the reward per function: this part is crucial, because the rewards are normalized per group and the
        # completions may be distributed across processes
        first_rewards_per_func = gather(first_rewards_per_func)
        second_rewards_per_func = gather(second_rewards_per_func)
        # mask：只对真正的全局异常样本做屏蔽
        is_mask_reward_first = (
            self.accelerator.gather_for_metrics(torch.tensor(mask_flag, device=device))
            .bool()
            .view(-1, self.num_generations)
        )

        # ===========================
        # Standard GRPO: compute ONE outcome reward per completion, then group-normalize once.
        # - rewards: (N, ) scalar per sampled trajectory (completion)
        # - advantages: computed AFTER completion ends, then broadcast to tokens in the loss
        # ===========================
        traj_rewards_per_func = first_rewards_per_func + second_rewards_per_func

        traj_rewards = (
            traj_rewards_per_func * self.reward_weights.to(device).unsqueeze(0)
        ).nansum(dim=1)
        traj_rewards = traj_rewards.view(-1, self.num_generations)

        # Compute grouped-wise rewards (per prompt group)
        traj_mean_grouped_rewards = traj_rewards.mean(dim=1)
        traj_std_grouped_rewards = traj_rewards.std(dim=1)

        # masked completions do not contribute to mean/std
        index = self.accelerator.process_index // self.num_generations
        mask_first = is_mask_reward_first[index]

        # For trajectory/outcome-level advantage, only the "global mask" (mask_flag) should exclude samples.
        # The local 2nd-stage mask keeps training the 1st stage, so it SHOULD remain in group stats.
        mask_traj = mask_first
        if torch.sum(~mask_traj) < self.num_generations and torch.sum(~mask_traj) > 1:
            traj_mask_mean = torch.mean(traj_rewards[index][~mask_traj])
            traj_mask_std = torch.std(traj_rewards[index][~mask_traj])
            traj_mean_grouped_rewards[index] = traj_mask_mean
            traj_std_grouped_rewards[index] = traj_mask_std
        elif torch.sum(~mask_traj) == 1:
            traj_mean_grouped_rewards[index] = traj_rewards[index][~mask_traj]
            traj_std_grouped_rewards[index] = 1

        # Slice to keep only the local part of the data
        process_slice = slice(
            self.accelerator.process_index * len(inputs),
            (self.accelerator.process_index + 1) * len(inputs),
        )

        # Normalize the outcome rewards to compute the advantages (scalar per trajectory).
        traj_mean_grouped_rewards = traj_mean_grouped_rewards.repeat_interleave(
            self.num_generations, dim=0
        )
        traj_std_grouped_rewards = traj_std_grouped_rewards.repeat_interleave(
            self.num_generations, dim=0
        )
        traj_rewards_flat = traj_rewards.flatten()
        traj_advantages = traj_rewards_flat - traj_mean_grouped_rewards
        if self.scale_rewards:
            traj_advantages = traj_advantages / (traj_std_grouped_rewards + 1e-4)
        traj_advantages = traj_advantages[process_slice]

        # Log the metrics
        if mode == "train":
            self.state.num_input_tokens_seen += (
                self.accelerator.gather_for_metrics(attention_mask.sum()).sum().item()
            )
        self._metrics[mode]["num_tokens"] = [self.state.num_input_tokens_seen]

        is_sample = self.accelerator.gather_for_metrics(
            torch.tensor(
                [
                    is_sample,
                ],
                dtype=torch.float,
                device=device,
            )
        )
        self._metrics[mode]["is_sample"].append(is_sample.float().mean().item())
        tool_requested_metric = self.accelerator.gather_for_metrics(
            torch.tensor([tool_requested], dtype=torch.float, device=device)
        )
        self._metrics[mode]["tool_requested_rate"].append(
            tool_requested_metric.float().mean().item()
        )
        real_second_stage_metric = self.accelerator.gather_for_metrics(
            torch.tensor([real_second_stage], dtype=torch.float, device=device)
        )
        self._metrics[mode]["real_second_stage_rate"].append(
            real_second_stage_metric.float().mean().item()
        )
        sync_shell_metric = self.accelerator.gather_for_metrics(
            torch.tensor([sync_shell_rate], dtype=torch.float, device=device)
        )
        self._metrics[mode]["sync_shell_rate"].append(
            sync_shell_metric.float().mean().item()
        )
        self._metrics[mode]["skipped_prompt_rate"].append(0.0)
        protocol_gate_metric = self.accelerator.gather_for_metrics(
            torch.tensor(
                [1.0 if protocol_health_result.should_zero_rewards() else 0.0],
                dtype=torch.float,
                device=device,
            )
        )
        self._metrics[mode]["protocol_health/gate_zero_rate"].append(
            protocol_gate_metric.float().mean().item()
        )
        protocol_stage1_issue = self.accelerator.gather_for_metrics(
            torch.tensor(
                [1.0 if protocol_health_result.stage1_issue else 0.0],
                dtype=torch.float,
                device=device,
            )
        )
        self._metrics[mode]["protocol_health/stage1_issue_rate"].append(
            protocol_stage1_issue.float().mean().item()
        )
        protocol_stage2_issue = self.accelerator.gather_for_metrics(
            torch.tensor(
                [1.0 if protocol_health_result.stage2_issue else 0.0],
                dtype=torch.float,
                device=device,
            )
        )
        self._metrics[mode]["protocol_health/stage2_issue_rate"].append(
            protocol_stage2_issue.float().mean().item()
        )
        protocol_judge_called = self.accelerator.gather_for_metrics(
            torch.tensor(
                [1.0 if protocol_health_result.judge_called else 0.0],
                dtype=torch.float,
                device=device,
            )
        )
        self._metrics[mode]["protocol_health/judge_called_rate"].append(
            protocol_judge_called.float().mean().item()
        )
        protocol_skipped_by_format = self.accelerator.gather_for_metrics(
            torch.tensor(
                [1.0 if protocol_health_result.skipped_by_format_reward else 0.0],
                dtype=torch.float,
                device=device,
            )
        )
        self._metrics[mode]["protocol_health/skipped_by_format_reward_rate"].append(
            protocol_skipped_by_format.float().mean().item()
        )
        for failure_mode in (
            "letter_spaced",
            "meaningless_repetition",
            "gibberish",
            "template_zoom_shortcut",
            "overlong_nonconvergent_think",
            "other_format_valid_collapse",
        ):
            mode_metric = self.accelerator.gather_for_metrics(
                torch.tensor(
                    [
                        1.0
                        if failure_mode in protocol_health_result.failure_modes
                        else 0.0
                    ],
                    dtype=torch.float,
                    device=device,
                )
            )
            self._metrics[mode][f"protocol_health/{failure_mode}_rate"].append(
                mode_metric.float().mean().item()
            )

        # ===========================
        # Length metrics (two-stage)
        #
        # New, readable namespaces:
        # - `first_stage/seq/*`: total non-pad tokens in (stage-1 prompt + stage-1 completion)
        # - `first_stage/completions/*`: stage-1 completion length (after masks are applied)
        # - `second_stage/completions/*`: stage-2 completion length (after masks are applied)
        #
        # NOTE: Previously `completions/*` incorrectly logged `attention_mask.sum(1)`,
        # which includes multimodal prompt tokens and can be ~O(1e4-1e5).
        # ===========================
        agg_seq_len = self.accelerator.gather_for_metrics(attention_mask.sum(1))
        self._metrics[mode]["first_stage/seq/mean_length"].append(
            agg_seq_len.float().mean().item()
        )
        self._metrics[mode]["first_stage/seq/min_length"].append(
            agg_seq_len.float().min().item()
        )
        self._metrics[mode]["first_stage/seq/max_length"].append(
            agg_seq_len.float().max().item()
        )

        # Stage-1 completion lengths
        agg_c1_len = self.accelerator.gather_for_metrics(completion_mask.sum(1))
        self._metrics[mode]["first_stage/completions/mean_length"].append(
            agg_c1_len.float().mean().item()
        )
        self._metrics[mode]["first_stage/completions/min_length"].append(
            agg_c1_len.float().min().item()
        )
        self._metrics[mode]["first_stage/completions/max_length"].append(
            agg_c1_len.float().max().item()
        )

        agg_c1_terminated = self.accelerator.gather_for_metrics(is_eos_first.any(dim=1))
        term_c1_len = agg_c1_len[agg_c1_terminated]
        clipped_ratio_c1 = 1 - len(term_c1_len) / len(agg_c1_len)
        self._metrics[mode]["first_stage/completions/clipped_ratio"].append(
            clipped_ratio_c1
        )
        if len(term_c1_len) == 0:
            term_c1_len = torch.zeros(1, device=device)
        self._metrics[mode]["first_stage/completions/mean_terminated_length"].append(
            term_c1_len.float().mean().item()
        )
        self._metrics[mode]["first_stage/completions/min_terminated_length"].append(
            term_c1_len.float().min().item()
        )
        self._metrics[mode]["first_stage/completions/max_terminated_length"].append(
            term_c1_len.float().max().item()
        )

        # Stage-2 completion lengths
        agg_c2_len = self.accelerator.gather_for_metrics(answer_completion_mask.sum(1))
        self._metrics[mode]["second_stage/completions/mean_length"].append(
            agg_c2_len.float().mean().item()
        )
        self._metrics[mode]["second_stage/completions/min_length"].append(
            agg_c2_len.float().min().item()
        )
        self._metrics[mode]["second_stage/completions/max_length"].append(
            agg_c2_len.float().max().item()
        )

        # `is_eos_second` should always exist if stage-2 generation succeeded.
        if "is_eos_second" in locals():
            agg_c2_terminated = self.accelerator.gather_for_metrics(
                is_eos_second.any(dim=1)
            )
            term_c2_len = agg_c2_len[agg_c2_terminated]
            clipped_ratio_c2 = 1 - len(term_c2_len) / len(agg_c2_len)
            self._metrics[mode]["second_stage/completions/clipped_ratio"].append(
                clipped_ratio_c2
            )
            if len(term_c2_len) == 0:
                term_c2_len = torch.zeros(1, device=device)
            self._metrics[mode][
                "second_stage/completions/mean_terminated_length"
            ].append(term_c2_len.float().mean().item())
            self._metrics[mode][
                "second_stage/completions/min_terminated_length"
            ].append(term_c2_len.float().min().item())
            self._metrics[mode][
                "second_stage/completions/max_terminated_length"
            ].append(term_c2_len.float().max().item())

        # Calculate mean reward per function, but only for samples where the function was applied (non-NaN values)
        for i, reward_func_name in enumerate(self.reward_func_names):
            mean_rewards = torch.nanmean(traj_rewards_per_func[:, i]).item()
            self._metrics[mode][f"rewards/{reward_func_name}/mean"].append(mean_rewards)
            std_rewards = nanstd(traj_rewards_per_func[:, i]).item()
            self._metrics[mode][f"rewards/{reward_func_name}/std"].append(std_rewards)
        self._metrics[mode]["reward"].append(traj_mean_grouped_rewards.mean().item())
        self._metrics[mode]["reward_std"].append(traj_std_grouped_rewards.mean().item())

        # Log prompt and completion texts
        self._textual_logs["prompt"].extend(gather_object(prompts_text))
        logged_trajectory = _build_logged_trajectory(
            info,
            answer_info,
            include_stage2=second_stage_execution.run_real_stage2,
        )
        self._textual_logs["completion"].extend(gather_object([logged_trajectory]))
        for i, name in enumerate(self.reward_func_names):
            self._textual_logs["rewards"][name].extend(
                traj_rewards_per_func[:, i].tolist()
            )
        # 训练整体 mask（沿用第一阶段 mask_flag，便于与历史日志对齐）
        is_mask = self.accelerator.gather_for_metrics(
            torch.tensor(mask_flag, device=device)
        )
        self._metrics[mode]["is_mask"].append(is_mask.float().mean().item())
        dprint(info)
        # ================================
        # Multi-turn trajectory inputs (single forward/loss/backward)
        # - Build full conversation: [system, user1, assistant1, user2, assistant2]
        # - Tokenize once; use response_mask to select assistant tokens from both turns.
        # ================================
        reuse_prompt_inputs_for_trajectory = _env_flag(
            "OR_REUSE_PROMPT_INPUTS_FOR_TRAJECTORY", "1"
        )
        if reuse_prompt_inputs_for_trajectory:
            stage2_trace("before_full_concat")
            # Preserve the old "trim at first EOS" behavior, but avoid
            # answer_completion_valid_mask.sum().item() on CUDA. batch_decode already
            # needs a host copy, so a CPU list scan is the lower-risk sync point.
            completion_id_list = answer_completion_ids[0].detach().cpu().tolist()
            eos_token_id = self.processing_class.eos_token_id
            try:
                completion_valid_len = completion_id_list.index(eos_token_id) + 1
            except ValueError:
                completion_valid_len = len(completion_id_list)
            completion_valid_len = max(
                0, min(completion_valid_len, int(answer_completion_ids.size(1)))
            )
            answer_completion_ids_full = answer_completion_ids[:, :completion_valid_len]
            answer_completion_attention = torch.ones(
                answer_completion_ids_full.shape,
                dtype=_answer_prompt_mask.dtype,
                device=_answer_prompt_mask.device,
            )
            input_ids_full = torch.cat(
                [answer_prompt_ids, answer_completion_ids_full], dim=1
            )
            attention_mask_full = torch.cat(
                [_answer_prompt_mask, answer_completion_attention], dim=1
            )

            response_mask_full = torch.zeros_like(input_ids_full, dtype=torch.int32)
            prompt_spans = find_assistant_spans(answer_prompt_ids[0])
            spans = []
            if len(prompt_spans) > 0:
                s1, e1 = prompt_spans[0]
                if s1 < e1:
                    response_mask_full[:, s1:e1] = 1
                    spans.append((s1, e1))

            second_start = int(answer_prompt_ids.size(1))
            second_end = second_start + completion_valid_len
            if second_start < second_end:
                response_mask_full[:, second_start:second_end] = (
                    answer_completion_mask[:, :completion_valid_len]
                    .to(device=response_mask_full.device, dtype=torch.int32)
                )
                spans.append((second_start, second_end))

            # Apply local/global masks on assistant spans.
            if mask_flag:
                response_mask_full[:] = 0
            elif sync_shell_only and len(spans) >= 2:
                s2, e2 = spans[1]
                if s2 < e2:
                    response_mask_full[:, s2:e2] = 0

            multimodal_inputs_full = {
                k: answer_prompt_inputs[k] if k in answer_prompt_inputs else None
                for k in multimodal_keywords
            }
            stage2_trace(
                "after_full_concat "
                f"prompt_shape={tuple(answer_prompt_ids.shape)} "
                f"completion_tokens={completion_valid_len} "
                f"loss_mask_shape={tuple(answer_completion_mask[:, :completion_valid_len].shape)}"
            )
        else:
            full_messages = list(answer_messages) + [
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": answer_info}],
                }
            ]

            # Reuse the multimodal decode results from second-stage process_mm_info to avoid extra CPU work.
            full_text = self.processing_class.apply_chat_template(
                full_messages, add_generation_prompt=False
            )
            full_prompts_text = [full_text]

            # Avoid padding to prevent PAD-token trimming side effects.
            stage2_trace("before_full_processor")
            full_inputs = self.processing_class(
                text=full_prompts_text,
                audio=answer_audios,
                images=answer_images,
                videos=answer_videos,
                return_tensors="pt",
                padding=False,
                add_special_tokens=False,
                use_audio_in_video=self.use_audio_in_video,
                video_durations=answer_video_durations,
                **answer_video_kwargs,
            )
            full_inputs = super()._prepare_inputs(full_inputs)
            input_ids_full = full_inputs["input_ids"]
            attention_mask_full = full_inputs["attention_mask"]
            stage2_trace(
                "after_full_processor "
                f"input_shape={tuple(input_ids_full.shape)}"
            )

            spans = find_assistant_spans(input_ids_full[0])
            response_mask_full = torch.zeros_like(input_ids_full, dtype=torch.int32)

            # Fill response mask for two assistant turns.
            for s, e in spans[:2]:
                if s < e:
                    response_mask_full[:, s:e] = 1

            # Apply local/global masks on assistant spans.
            if mask_flag:
                response_mask_full[:] = 0
            elif sync_shell_only:
                # Mask out the entire second assistant turn.
                if len(spans) >= 2:
                    s2, e2 = spans[1]
                    if s2 < e2:
                        response_mask_full[:, s2:e2] = 0

            multimodal_inputs_full = {
                k: full_inputs[k] if k in full_inputs else None
                for k in multimodal_keywords
            }

        try:
            trace_rank = getattr(self.accelerator, "process_index", 0)
            print(
                "[TRACE_LEN] "
                f"rank={trace_rank} "
                f"global_step={self.state.global_step} "
                f"input_ids_full={tuple(input_ids_full.shape)} "
                f"attention_mask_shape={tuple(attention_mask_full.shape)} "
                f"response_mask_shape={tuple(response_mask_full.shape)} "
                f"assistant_spans={spans[:2]} "
                f"mask_flag={bool(mask_flag)} "
                f"sync_shell_only={bool(sync_shell_only)}",
                flush=True,
            )
        except Exception as e:
            dprint(f"[TRACE_LEN] failed to print trajectory length: {e}")

        with torch.no_grad():
            if self.num_iterations == 1:
                stage2_trace("skip_old_logps num_iterations=1")
                old_per_token_logps_full = None
            else:
                stage2_trace("before_old_logps")
                old_per_token_logps_full = self._get_per_token_logps(
                    self.model,
                    input_ids_full,
                    attention_mask_full,
                    **multimodal_inputs_full,
                )
                stage2_trace("after_old_logps")
            if self.beta == 0.0:
                stage2_trace("skip_ref_logps beta=0")
                ref_per_token_logps_full = None
            elif self.ref_model is not None:
                stage2_trace("before_ref_logps ref_model")
                with torch.no_grad():
                    ref_per_token_logps_full = self._get_per_token_logps(
                        self.ref_model,
                        input_ids_full,
                        attention_mask_full,
                        **multimodal_inputs_full,
                    )
                stage2_trace("after_ref_logps ref_model")
            else:
                with self.accelerator.unwrap_model(self.model).disable_adapter():
                    stage2_trace("before_ref_logps adapter_disabled")
                    with torch.no_grad():
                        ref_per_token_logps_full = self._get_per_token_logps(
                            self.model,
                            input_ids_full,
                            attention_mask_full,
                            **multimodal_inputs_full,
                        )
                    stage2_trace("after_ref_logps adapter_disabled")

        # Cleanup now that we have full_inputs
        try:
            del answer_audios, answer_images, answer_videos, answer_video_kwargs
        except NameError:
            pass
        _maybe_empty_cache()

        combined_inputs = {
            "trajectory": {
                "input_ids": input_ids_full,
                "attention_mask": attention_mask_full,
                "response_mask": response_mask_full,
                "advantages": traj_advantages,
                "old_per_token_logps": old_per_token_logps_full,
                "ref_per_token_logps": ref_per_token_logps_full,
                "multimodal_inputs": multimodal_inputs_full,
            },
            "sync_shell_only": bool(sync_shell_only),
        }
        self._buffered_inputs[self._step % self.args.gradient_accumulation_steps] = (
            combined_inputs
        )
        return combined_inputs

    def _compute_loss_trajectory(
        self,
        model,
        inputs,
        log_metrics: bool = True,
        log_entropy: bool = True,
    ):
        loss_trace(
            "trajectory_enter_start",
            step=getattr(self.state, "global_step", None),
        )
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        response_mask = inputs["response_mask"].to(dtype=torch.int32)
        multimodal_inputs = inputs["multimodal_inputs"]

        # Align mask to per_token_logps (which corresponds to tokens at positions [1..L-1])
        loss_mask = (response_mask[:, 1:] > 0).to(dtype=torch.int32)
        loss_mask = loss_mask * (attention_mask[:, 1:] > 0).to(dtype=torch.int32)
        loss_trace(
            "trajectory_enter "
            f"input_ids={tuple(input_ids.shape)} "
            f"attention_mask={tuple(attention_mask.shape)} "
            f"loss_mask={tuple(loss_mask.shape)}",
            step=getattr(self.state, "global_step", None),
        )

        if log_metrics and log_entropy:
            loss_trace(
                "before_policy_logps entropy=True",
                step=getattr(self.state, "global_step", None),
            )
            per_token_logps, per_token_entropy = self._get_per_token_logps(
                model,
                input_ids,
                attention_mask,
                return_entropy=True,
                **multimodal_inputs,
            )
        else:
            loss_trace(
                "before_policy_logps entropy=False",
                step=getattr(self.state, "global_step", None),
            )
            per_token_logps = self._get_per_token_logps(
                model,
                input_ids,
                attention_mask,
                return_entropy=False,
                **multimodal_inputs,
            )
            per_token_entropy = None
        loss_trace(
            f"after_policy_logps shape={tuple(per_token_logps.shape)}",
            step=getattr(self.state, "global_step", None),
        )

        # KL divergence (token-level) against reference
        if self.beta != 0.0:
            ref_per_token_logps = inputs["ref_per_token_logps"]
            per_token_kl = (
                torch.exp(ref_per_token_logps - per_token_logps)
                - (ref_per_token_logps - per_token_logps)
                - 1
            )

        advantages = inputs["advantages"]  # (B,)
        old_per_token_logps = (
            inputs["old_per_token_logps"]
            if inputs["old_per_token_logps"] is not None
            else per_token_logps.detach()
        )

        coef_1 = torch.exp(per_token_logps - old_per_token_logps)
        coef_2 = torch.clamp(coef_1, 1 - self.epsilon_low, 1 + self.epsilon_high)
        per_token_loss1 = coef_1 * advantages.unsqueeze(1)
        per_token_loss2 = coef_2 * advantages.unsqueeze(1)
        per_token_loss = -torch.min(per_token_loss1, per_token_loss2)
        if self.beta != 0.0:
            per_token_loss = per_token_loss + self.beta * per_token_kl

        if self.loss_type == "grpo":
            loss = (
                (per_token_loss * loss_mask).sum(-1) / loss_mask.sum(-1).clamp(min=1.0)
            ).mean()
        elif self.loss_type == "bnpo":
            loss = (per_token_loss * loss_mask).sum() / loss_mask.sum().clamp(min=1.0)
        elif self.loss_type == "dr_grpo":
            loss = (per_token_loss * loss_mask).sum() / (
                per_token_loss.size(0) * self.max_completion_length
            )
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")
        loss_trace(
            f"loss_tensor_ready shape={tuple(loss.shape)} dtype={loss.dtype}",
            step=getattr(self.state, "global_step", None),
        )

        if not log_metrics:
            loss_trace(
                "trajectory_return_no_metrics",
                step=getattr(self.state, "global_step", None),
            )
            return loss

        mode = "eval" if self.control.should_evaluate else "train"

        # Entropy metrics (masked on assistant tokens only)
        if per_token_entropy is not None:
            mean_entropy = (per_token_entropy * loss_mask).sum() / loss_mask.sum().clamp(
                min=1.0
            )
            gathered_entropy = self.accelerator.gather_for_metrics(mean_entropy)
            self._metrics[mode]["entropy/mean"].append(gathered_entropy.nanmean().item())
            self._metrics[mode]["entropy/min"].append(nanmin(gathered_entropy).item())
            self._metrics[mode]["entropy/max"].append(nanmax(gathered_entropy).item())

        if self.beta != 0.0:
            mean_kl = (per_token_kl * loss_mask).sum() / loss_mask.sum().clamp(min=1.0)
            self._metrics[mode]["kl"].append(
                self.accelerator.gather_for_metrics(mean_kl).nanmean().item()
            )

        # Clip ratio metrics
        is_low_clipped = (coef_1 < 1 - self.epsilon_low) & (advantages.unsqueeze(1) < 0)
        is_high_clipped = (coef_1 > 1 + self.epsilon_high) & (
            advantages.unsqueeze(1) > 0
        )
        is_region_clipped = is_low_clipped | is_high_clipped

        low_clip = (
            is_low_clipped.to(loss_mask.dtype) * loss_mask
        ).sum() / loss_mask.sum().clamp(min=1.0)
        high_clip = (
            is_high_clipped.to(loss_mask.dtype) * loss_mask
        ).sum() / loss_mask.sum().clamp(min=1.0)
        clip_ratio = (
            is_region_clipped.to(loss_mask.dtype) * loss_mask
        ).sum() / loss_mask.sum().clamp(min=1.0)

        gathered_low_clip = self.accelerator.gather_for_metrics(low_clip)
        self._metrics[mode]["clip_ratio/low_mean"].append(
            gathered_low_clip.nanmean().item()
        )
        self._metrics[mode]["clip_ratio/low_min"].append(
            nanmin(gathered_low_clip).item()
        )
        gathered_high_clip = self.accelerator.gather_for_metrics(high_clip)
        self._metrics[mode]["clip_ratio/high_mean"].append(
            gathered_high_clip.nanmean().item()
        )
        self._metrics[mode]["clip_ratio/high_max"].append(
            nanmax(gathered_high_clip).item()
        )
        gathered_clip_ratio = self.accelerator.gather_for_metrics(clip_ratio)
        self._metrics[mode]["clip_ratio/region_mean"].append(
            gathered_clip_ratio.nanmean().item()
        )

        loss_trace(
            "trajectory_return_with_metrics",
            step=getattr(self.state, "global_step", None),
        )
        return loss

    def compute_liger_loss(self, model, inputs):
        # Compute the per-token log probabilities for the model
        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = (
            inputs["completion_ids"],
            inputs["completion_mask"],
        )
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logits_to_keep = completion_ids.size(
            1
        )  # we only need to compute the logits for the completion tokens

        # get the last hidden state of the model
        last_hidden_state = self._get_last_hidden_state(
            model, input_ids, attention_mask, logits_to_keep
        )
        unwrapped_model = self.accelerator.unwrap_model(model)
        # compute loss and metrics using liger grpo loss
        loss, metrics = self.liger_grpo_loss(
            _input=last_hidden_state,
            lin_weight=unwrapped_model.lm_head.weight,
            selected_token_ids=completion_ids,
            attention_mask=completion_mask,
            advantages=inputs["advantages"],
            bias=unwrapped_model.lm_head.bias,
            ref_per_token_logps=inputs["ref_per_token_logps"],
            old_per_token_logps=inputs["old_per_token_logps"],
        )
        # Extract metrics from the liger_grpo_loss output
        # KL divergence is the first metric when beta is non-zero
        mean_kl = metrics[0] if self.beta != 0.0 else None
        clip_ratio = metrics[-1]

        mode = "eval" if self.control.should_evaluate else "train"
        if self.beta != 0.0:
            self._metrics[mode]["kl"].append(
                self.accelerator.gather_for_metrics(mean_kl).mean().item()
            )
        self._metrics[mode]["clip_ratio"].append(
            self.accelerator.gather_for_metrics(clip_ratio).mean().item()
        )
        return loss

    @profiling_decorator
    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        if return_outputs:
            raise ValueError("The GRPOTrainer does not support returning outputs")
        # New: trajectory-style multi-turn loss (single forward/loss/backward).
        if isinstance(inputs, dict) and "trajectory" in inputs:
            if inputs.get("skipped_prompt", False):
                mode = "eval" if self.control.should_evaluate else "train"
                zero_loss = torch.zeros(
                    (),
                    dtype=torch.float32,
                    device=self.accelerator.device,
                    requires_grad=True,
                )
                loss_trace(
                    f"compute_loss_skip_prompt reason={inputs.get('skip_reason', 'unknown')}",
                    step=getattr(self.state, "global_step", None),
                )
                if mode == "train":
                    self._metrics[mode]["loss_total"].append(0.0)
                    self._metrics[mode]["sync_shell_only"].append(0.0)
                return zero_loss
            if self.use_liger_loss:
                raise ValueError(
                    "Trajectory mode does not support `use_liger_loss` currently."
                )
            traj_inputs = inputs["trajectory"]
            log_entropy = not _env_flag("GRPO_DISABLE_ENTROPY", default="0")
            loss_trace(
                f"compute_loss_before trajectory log_entropy={log_entropy}",
                step=getattr(self.state, "global_step", None),
            )
            loss_traj = self._compute_loss_trajectory(
                model, traj_inputs, log_metrics=True, log_entropy=log_entropy
            )
            loss_trace(
                "compute_loss_after trajectory",
                step=getattr(self.state, "global_step", None),
            )

            # Log trajectory loss (train only)
            mode = "eval" if self.control.should_evaluate else "train"
            if mode == "train":
                loss_trace(
                    "compute_loss_before_loss_total_gather",
                    step=getattr(self.state, "global_step", None),
                )
                lt = (
                    self.accelerator.gather_for_metrics(
                        loss_traj.detach().float().view(1)
                    )
                    .mean()
                    .item()
                )
                loss_trace(
                    f"compute_loss_after_loss_total_gather value={lt}",
                    step=getattr(self.state, "global_step", None),
                )
                self._metrics[mode]["loss_total"].append(lt)
                sync_shell = float(inputs.get("sync_shell_only", 0.0))
                self._metrics[mode]["sync_shell_only"].append(sync_shell)
            loss_trace(
                "compute_loss_return",
                step=getattr(self.state, "global_step", None),
            )
            return loss_traj
        raise ValueError(
            "Unexpected inputs for GRPOTrainer.compute_loss: expected `trajectory` inputs."
        )

    def _compute_loss(self, model, inputs, log_metrics: bool = True):
        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = (
            inputs["completion_ids"],
            inputs["completion_mask"],
        )
        multimodal_inputs = inputs["multimodal_inputs"]

        # Concatenate for full sequence
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)

        # Get the current policy's log probabilities (and entropy if log_metrics is True)
        if log_metrics:
            per_token_logps, per_token_entropy = self._get_per_token_logps(
                model,
                input_ids,
                attention_mask,
                return_entropy=True,
                **multimodal_inputs,
            )
            # Get rid of the prompt (-1 because of the shift done in get_per_token_logps)
            per_token_entropy = per_token_entropy[:, prompt_ids.size(1) - 1 :]
        else:
            per_token_logps = self._get_per_token_logps(
                model,
                input_ids,
                attention_mask,
                return_entropy=False,
                **multimodal_inputs,
            )
        # Get rid of the prompt (-1 because of the shift done in get_per_token_logps)
        per_token_logps = per_token_logps[:, prompt_ids.size(1) - 1 :]

        # Compute the KL divergence between the model and the reference model
        if self.beta != 0.0:
            ref_per_token_logps = inputs["ref_per_token_logps"]
            per_token_kl = (
                torch.exp(ref_per_token_logps - per_token_logps)
                - (ref_per_token_logps - per_token_logps)
                - 1
            )

        # Compute the loss
        advantages = inputs["advantages"]
        # When using num_iterations == 1, old_per_token_logps == per_token_logps, so we can skip it's computation (see
        # _generate_and_score_completions) and use per_token_logps.detach() instead.
        old_per_token_logps = (
            inputs["old_per_token_logps"]
            if inputs["old_per_token_logps"] is not None
            else per_token_logps.detach()
        )
        ###############################
        # for generation we fixed the prefix, old_per_token_logps is 0.5
        # if self.state.global_step % self.num_iterations == 1:
        #     # print(input_ids[:, prompt_ids.size(1) - 1:prompt_ids.size(1) + 2])
        #     old_per_token_logps[:, 1] = torch.log(torch.tensor([0.5], dtype=old_per_token_logps.dtype, device=old_per_token_logps.device))
        ###############################
        coef_1 = torch.exp(per_token_logps - old_per_token_logps)
        coef_2 = torch.clamp(coef_1, 1 - self.epsilon_low, 1 + self.epsilon_high)
        per_token_loss1 = coef_1 * advantages.unsqueeze(1)
        per_token_loss2 = coef_2 * advantages.unsqueeze(1)
        per_token_loss = -torch.min(per_token_loss1, per_token_loss2)
        if self.beta != 0.0:
            per_token_loss = per_token_loss + self.beta * per_token_kl

        if self.loss_type == "grpo":
            loss = (
                (per_token_loss * completion_mask).sum(-1)
                / completion_mask.sum(-1).clamp(min=1.0)
            ).mean()
        elif self.loss_type == "bnpo":
            loss = (
                per_token_loss * completion_mask
            ).sum() / completion_mask.sum().clamp(min=1.0)
        elif self.loss_type == "dr_grpo":
            loss = (per_token_loss * completion_mask).sum() / (
                per_token_loss.size(0) * self.max_completion_length
            )
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

        # Log the metrics (optional)
        mode = "eval" if self.control.should_evaluate else "train"
        if not log_metrics:
            return loss

        # Log entropy metrics (策略熵，用于监控探索程度)
        # 熵越高表示策略越不确定/更多探索；熵降低过快可能表示策略过早收敛
        mean_entropy = (
            per_token_entropy * completion_mask
        ).sum() / completion_mask.sum().clamp(min=1.0)
        gathered_entropy = self.accelerator.gather_for_metrics(mean_entropy)
        self._metrics[mode]["entropy/mean"].append(gathered_entropy.nanmean().item())
        self._metrics[mode]["entropy/min"].append(nanmin(gathered_entropy).item())
        self._metrics[mode]["entropy/max"].append(nanmax(gathered_entropy).item())

        if self.beta != 0.0:
            mean_kl = (
                per_token_kl * completion_mask
            ).sum() / completion_mask.sum().clamp(min=1.0)
            self._metrics[mode]["kl"].append(
                self.accelerator.gather_for_metrics(mean_kl).nanmean().item()
            )

        # Compute the clipped probability ratios
        is_low_clipped = (coef_1 < 1 - self.epsilon_low) & (advantages.unsqueeze(1) < 0)
        is_high_clipped = (coef_1 > 1 + self.epsilon_high) & (
            advantages.unsqueeze(1) > 0
        )
        is_region_clipped = is_low_clipped | is_high_clipped

        low_clip = (is_low_clipped * completion_mask).sum() / completion_mask.sum()
        high_clip = (is_high_clipped * completion_mask).sum() / completion_mask.sum()
        clip_ratio = (is_region_clipped * completion_mask).sum() / completion_mask.sum()

        gathered_low_clip = self.accelerator.gather_for_metrics(low_clip)
        self._metrics[mode]["clip_ratio/low_mean"].append(
            gathered_low_clip.nanmean().item()
        )
        self._metrics[mode]["clip_ratio/low_min"].append(
            nanmin(gathered_low_clip).item()
        )
        gathered_high_clip = self.accelerator.gather_for_metrics(high_clip)
        self._metrics[mode]["clip_ratio/high_mean"].append(
            gathered_high_clip.nanmean().item()
        )
        self._metrics[mode]["clip_ratio/high_max"].append(
            nanmax(gathered_high_clip).item()
        )
        gathered_clip_ratio = self.accelerator.gather_for_metrics(clip_ratio)
        self._metrics[mode]["clip_ratio/region_mean"].append(
            gathered_clip_ratio.nanmean().item()
        )
        return loss

    def prediction_step(
        self,
        model,
        inputs,
        prediction_loss_only,
        ignore_keys: Optional[list[str]] = None,
    ):
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad():
            with self.compute_loss_context_manager():
                loss = self.compute_loss(model, inputs)
            loss = loss.mean().detach()
        return loss, None, None

    def log(self, logs: dict[str, float], start_time: Optional[float] = None) -> None:
        mode = "eval" if self.control.should_evaluate else "train"
        metrics = {
            key: sum(val) / len(val) for key, val in self._metrics[mode].items()
        }  # average the metrics

        # This method can be called both in training and evaluation. When called in evaluation, the keys in `logs`
        # start with "eval_". We need to add the prefix "eval_" to the keys in `metrics` to match the format.
        if mode == "eval":
            metrics = {f"eval_{key}": val for key, val in metrics.items()}

        # 显式添加 global_step 到日志中，用于 WandB 的 x 轴
        # 这确保 wandb.define_metric("train/*", step_metric="train/global_step") 能正确工作
        metrics["global_step"] = self.state.global_step

        logs = {**logs, **metrics}
        if version.parse(transformers.__version__) >= version.parse("4.47.0.dev0"):
            super().log(logs, start_time)
        else:  # transformers<=4.46
            super().log(logs)
        self._metrics[mode].clear()

        if self.accelerator.is_main_process and self.log_completions:
            if self.print_completions and is_rich_available():
                print_prompt_completions_sample(
                    self._textual_logs["prompt"],
                    self._textual_logs["completion"],
                    self._textual_logs["rewards"],
                    self.state.global_step,
                    self.num_completions_to_print,
                )

            if (
                self.args.report_to
                and "wandb" in self.args.report_to
                and wandb.run is not None
            ):
                import pandas as pd

                table = {
                    "step": [str(self.state.global_step)]
                    * len(self._textual_logs["prompt"]),
                    "prompt": self._textual_logs["prompt"],
                    "completion": self._textual_logs["completion"],
                    **self._textual_logs["rewards"],
                }
                df = pd.DataFrame(table)
                if self.wandb_log_unique_prompts:
                    df = df.drop_duplicates(subset=["prompt"])
                wandb.log({"completions": wandb.Table(dataframe=df)})
