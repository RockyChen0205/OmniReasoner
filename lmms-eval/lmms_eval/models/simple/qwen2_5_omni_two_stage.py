"""
Two-stage zoom-in reasoning model for Qwen2.5-Omni (Thinker-only).

Loads Qwen2_5OmniThinkerForConditionalGeneration directly (consistent with
lmms-engine training), avoiding the overhead of Talker weights.

Supports a two-stage inference pipeline:
  Stage 1 (Fast Scan):  Low FPS + low resolution global video scan.
                         Model outputs <think>...<interval>[start, end]</interval>
                         OR <think>...<answer>...</answer>.
  Stage 2 (Zoom-in):    High FPS + high resolution on the requested interval.
                         Builds a multi-turn conversation including Stage 1 context
                         and the zoomed-in video clip.

CPU-side caching: Stage 1 multimodal decode results (process_mm_info outputs) are
cached and reused when building Stage 2 inputs, avoiding redundant video decoding.

Usage:
    python -m lmms_eval \\
        --model qwen2_5_omni_two_stage \\
        --model_args pretrained=Qwen/Qwen2.5-Omni-7B,use_two_stage=true \\
        --tasks videomme \\
        --batch_size 1
"""

import os
from typing import List, Optional, Tuple, Union

import librosa
import numpy as np
import torch
from accelerate import Accelerator, DistributedType
from decord import VideoReader, cpu as decord_cpu
from loguru import logger as eval_logger
from moviepy import VideoFileClip
from PIL import Image
from tqdm import tqdm

from lmms_eval import utils
from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model
from lmms_eval.models.model_utils.audio_processing import split_audio
from lmms_eval.two_stage.constants import (
    FAST_FPS,
    FAST_MAX_FRAMES,
    FAST_VIDEO_MAX_PIXELS,
    FIRST_STAGE_PREFIX,
    STAGE2_AUDIO_MAX_SEC,
    STAGE2_SHORT_THRESHOLD_SEC,
    SECOND_STAGE_PREFIX,
    SLOW_FPS,
    SLOW_MAX_FRAMES,
    SLOW_VIDEO_MAX_PIXELS,
    SYSTEM_CORE_PROMPT,
)
from lmms_eval.two_stage.format_utils import (
    check_new_format,
    extract_interval_content,
)
from lmms_eval.two_stage.timeanchor_patch_bootstrap import bootstrap_timeanchor_patch

try:
    from qwen_omni_utils import process_mm_info
except ImportError:
    process_mm_info = None
    eval_logger.warning(
        "Failed to import qwen_omni_utils; "
        "Please install it via `pip install qwen-omni-utils[decord]`"
    )

# Import Thinker model and config (same as lmms-engine)
try:
    from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import (
        Qwen2_5OmniThinkerForConditionalGeneration,
    )
    from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import (
        Qwen2_5OmniThinkerConfig,
    )
except ImportError:
    # Fallback for older transformers versions
    from transformers import (
        Qwen2_5OmniForConditionalGeneration,
    )

    Qwen2_5OmniThinkerForConditionalGeneration = None
    Qwen2_5OmniThinkerConfig = None
    eval_logger.warning(
        "Qwen2_5OmniThinkerForConditionalGeneration not available in your "
        "transformers version. Will fall back to full model + disable_talker."
    )

from transformers import AutoConfig, Qwen2_5OmniProcessor

# Register Thinker config with AutoConfig so from_pretrained() can resolve
# the 'qwen2_5_omni_thinker' model_type in checkpoint config.json.
# Needed when the config class exists in transformers but isn't in CONFIG_MAPPING.
if Qwen2_5OmniThinkerConfig is not None:
    try:
        AutoConfig.register("qwen2_5_omni_thinker", Qwen2_5OmniThinkerConfig)
    except ValueError:
        pass  # Already registered in this transformers version


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

STAGE_SEPARATOR = "\n<|stage_sep|>\n"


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


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _safe_video_duration_seconds(video_path: str, default: float = 60.0) -> float:
    """Best-effort video duration probe using decord."""
    try:
        vr = VideoReader(video_path, ctx=decord_cpu(0))
        fps = float(vr.get_avg_fps())
        n = int(len(vr))
        del vr
        return float(n / max(fps, 1e-6))
    except Exception:
        return float(default)


def _validate_interval(
    interval: list,
    duration: float,
    min_length: float = 4.0,
) -> Optional[list]:
    """
    Validate and lightly normalize a [start, end] interval.

    Rules:
    - reject missing / negative intervals
    - swap reversed intervals
    - clamp to video bounds
    - expand short intervals to at least ``min_length`` when possible

    Returns the normalized interval or ``None`` if truly invalid.
    """
    if not interval or len(interval) < 2:
        return None
    start, end = float(interval[0]), float(interval[1])
    duration = float(duration)

    # Basic sanity
    if start < 0 or end < 0 or duration <= 0:
        return None

    # Swap if model outputs reversed order
    if start > end:
        start, end = end, start

    # Clamp to video bounds
    start = max(0.0, min(start, duration))
    end = max(0.0, min(end, duration))

    length = end - start
    if length <= 0:
        return None

    target_len = min(float(min_length), duration)
    if length < target_len:
        center = (start + end) / 2.0
        half = target_len / 2.0
        start = max(0.0, center - half)
        end = min(duration, start + target_len)
        start = max(0.0, end - target_len)
        eval_logger.debug(
            f"[Interval expanded] {interval} -> [{start:.1f}, {end:.1f}] "
            f"(target_len={target_len:.1f}s)"
        )

    return [start, end]


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


@register_model("qwen2_5_omni_two_stage")
class Qwen2_5_OmniTwoStage(lmms):
    """
    Qwen2.5-Omni Thinker with two-stage zoom-in reasoning.

    Loads Qwen2_5OmniThinkerForConditionalGeneration directly, consistent with
    lmms-engine training framework. Supports both:
      - Thinker-only checkpoints (from lmms-engine fine-tuning)
      - Full Qwen2.5-Omni checkpoints (auto-extracts thinker via base_model_prefix)
    """

    def __init__(
        self,
        pretrained: str = "Qwen/Qwen2.5-Omni-7B",
        device: Optional[str] = "cuda",
        device_map: Optional[str] = "auto",
        batch_size: Optional[Union[int, str]] = 1,
        use_cache: bool = True,
        attn_implementation: str = "eager",
        # Two-stage specific args
        use_two_stage: bool = True,
        max_zoom_iterations: int = 1,
        use_audio_in_video: bool = True,
        fast_fps: float = FAST_FPS,
        fast_max_frames: int = FAST_MAX_FRAMES,
        fast_max_pixels: int = FAST_VIDEO_MAX_PIXELS,
        slow_fps: float = SLOW_FPS,
        slow_max_frames: int = SLOW_MAX_FRAMES,
        slow_max_pixels: int = SLOW_VIDEO_MAX_PIXELS,
        max_new_tokens: int = 10240,
        system_prompt: Optional[str] = None,
        stage1_system_prompt: Optional[str] = None,
        stage2_system_prompt: Optional[str] = None,
        enable_timeanchor_patch: bool = True,
        **kwargs,
    ) -> None:
        super().__init__()
        if process_mm_info is None:
            raise ImportError(
                "qwen_omni_utils is required for qwen2_5_omni_two_stage. "
                "Install with: `pip install qwen-omni-utils[decord]`"
            )

        patch_mode = bootstrap_timeanchor_patch(enabled=enable_timeanchor_patch)
        if patch_mode != "disabled":
            eval_logger.info(
                f"TimeAnchor patch bootstrap succeeded via {patch_mode} path; "
                "TIMEANCHOR_SKIP_EMPTY_CHUNKS="
                f"{os.environ.get('TIMEANCHOR_SKIP_EMPTY_CHUNKS')}"
            )

        # ------------------------------------------------------------------
        # MPI 环境桥接: mpirun 注入的 OMPI_* 会让 accelerate 误走 MPI
        # 后端 (DistributedType.MULTI_CPU), 这里在 Accelerator() 之前
        # 清理, 让 accelerate 走 NCCL/DDP 路径.
        # ------------------------------------------------------------------
        self._bridge_mpi_env()

        # ------------------------------------------------------------------
        # Device setup (same logic as base qwen2_5_omni.py)
        # ------------------------------------------------------------------
        accelerator = Accelerator()
        if accelerator.num_processes > 1:
            self._device = torch.device(f"cuda:{accelerator.local_process_index}")
            self.device_map = f"cuda:{accelerator.local_process_index}"
        elif accelerator.num_processes == 1 and device_map == "auto":
            self._device = torch.device(device)
            self.device_map = device_map
        else:
            self._device = torch.device(f"cuda:{accelerator.local_process_index}")
            self.device_map = f"cuda:{accelerator.local_process_index}"

        # ------------------------------------------------------------------
        # Load Thinker model (consistent with lmms-engine)
        # ------------------------------------------------------------------
        self._is_thinker_only = False
        self._model = self._load_thinker_model(
            pretrained,
            attn_implementation=attn_implementation,
        )
        self._model.eval()

        # ------------------------------------------------------------------
        # Processor
        # ------------------------------------------------------------------
        self.processor = Qwen2_5OmniProcessor.from_pretrained(pretrained)
        self._tokenizer = self.processor.tokenizer
        self._config = self._model.config
        self.batch_size_per_gpu = int(batch_size)
        self.use_cache = use_cache
        base_prompt = system_prompt or SYSTEM_CORE_PROMPT
        self.stage1_system_prompt = stage1_system_prompt or base_prompt
        self.stage2_system_prompt = stage2_system_prompt or base_prompt

        # ------------------------------------------------------------------
        # Two-stage params
        # ------------------------------------------------------------------
        self.use_two_stage = use_two_stage
        self.max_zoom_iterations = max_zoom_iterations
        self.use_audio_in_video = use_audio_in_video
        self._max_new_tokens = int(max_new_tokens)

        # Fast stage (Stage 1) params
        self.fast_fps = float(fast_fps)
        self.fast_max_frames = int(fast_max_frames)
        self.fast_max_pixels = int(fast_max_pixels)

        # Slow stage (Stage 2) params
        self.slow_fps = float(slow_fps)
        self.slow_max_frames = int(slow_max_frames)
        self.slow_max_pixels = int(slow_max_pixels)

        # ------------------------------------------------------------------
        # Distributed setup
        # ------------------------------------------------------------------
        if accelerator.num_processes > 1:
            supported_types = {DistributedType.FSDP, DistributedType.MULTI_GPU}
            if accelerator.distributed_type not in supported_types:
                raise ValueError(
                    "Unsupported distributed type for qwen2_5_omni_two_stage: "
                    f"{accelerator.distributed_type}. "
                    "Expected one of {FSDP, MULTI_GPU}. "
                    f"num_processes={accelerator.num_processes}, "
                    f"LOCAL_RANK={os.environ.get('LOCAL_RANK')}, "
                    f"RANK={os.environ.get('RANK')}, "
                    f"WORLD_SIZE={os.environ.get('WORLD_SIZE')}, "
                    f"PMI_SIZE={os.environ.get('PMI_SIZE')}, "
                    f"OMPI_COMM_WORLD_SIZE={os.environ.get('OMPI_COMM_WORLD_SIZE')}, "
                    f"MV2_COMM_WORLD_SIZE={os.environ.get('MV2_COMM_WORLD_SIZE')}"
                )
            if accelerator.distributed_type == DistributedType.FSDP:
                self._model = accelerator.prepare(self._model)
            else:
                self._model = accelerator.prepare_model(
                    self._model, evaluation_mode=True
                )
            self.accelerator = accelerator
            if self.accelerator.is_local_main_process:
                eval_logger.info(
                    f"Using {accelerator.num_processes} devices with data parallelism"
                )
            self._rank = self.accelerator.process_index
            self._world_size = self.accelerator.num_processes
        else:
            self._rank = 0
            self._world_size = 1

        eval_logger.info(
            f"Qwen2.5-Omni Two-Stage (Thinker) initialized: "
            f"thinker_only={self._is_thinker_only}, "
            f"use_two_stage={use_two_stage}, "
            f"fast_fps={self.fast_fps}, slow_fps={self.slow_fps}, "
            f"use_audio_in_video={use_audio_in_video}, "
            f"max_new_tokens={self._max_new_tokens}"
        )

    # ------------------------------------------------------------------
    # MPI environment bridge
    # ------------------------------------------------------------------

    @staticmethod
    def _bridge_mpi_env() -> None:
        """Clean MPI env vars so accelerate uses NCCL/DDP instead of MPI.

        When launched via ``mpirun`` (e.g. K8s MPI Operator), MPI runtimes
        inject ``OMPI_*`` / ``PMI_*`` / ``MV2_*`` variables. ``accelerate``
        detects these and
        switches to the MPI backend (``DistributedType.MULTI_CPU``), which is
        incompatible with GPU-based evaluation.

        This method:
        1. Bridges MPI rank info → ``WORLD_SIZE/RANK/LOCAL_RANK``
        2. Removes all MPI marker envs from ``os.environ``
        """
        mpi_world_size = (
            os.environ.get("OMPI_COMM_WORLD_SIZE")
            or os.environ.get("PMI_SIZE")
            or os.environ.get("MV2_COMM_WORLD_SIZE")
        )
        if mpi_world_size is None:
            return

        mpi_rank = (
            os.environ.get("OMPI_COMM_WORLD_RANK")
            or os.environ.get("PMI_RANK")
            or os.environ.get("MV2_COMM_WORLD_RANK")
            or "0"
        )
        mpi_local_rank = (
            os.environ.get("OMPI_COMM_WORLD_LOCAL_RANK")
            or os.environ.get("MPI_LOCALRANKID")
            or os.environ.get("MV2_COMM_WORLD_LOCAL_RANK")
            or os.environ.get("LOCAL_RANK")
            or "0"
        )

        eval_logger.info(
            "[MPI bridge] Detected MPI env: "
            f"world_size={mpi_world_size}, rank={mpi_rank}, "
            f"local_rank={mpi_local_rank}"
        )
        os.environ.setdefault("WORLD_SIZE", mpi_world_size)
        os.environ.setdefault("RANK", mpi_rank)
        os.environ.setdefault("LOCAL_RANK", mpi_local_rank)

        # Remove all MPI marker vars so accelerate does not take MPI path.
        for key in list(os.environ):
            if key.startswith(("OMPI_", "OPAL_", "PMI_", "PMIX_", "MV2_")):
                del os.environ[key]
        eval_logger.info(
            "[MPI bridge] Cleared OMPI/PMI/PMIX/MV2 envs -> force NCCL/DDP path"
        )

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    def _load_thinker_model(self, pretrained: str, attn_implementation: str = "eager"):
        """
        Load the Thinker model. Supports both:
        - Thinker-only checkpoints (Qwen2_5OmniThinkerConfig)
        - Full Qwen2.5-Omni checkpoints (auto-extracts thinker weights
          via base_model_prefix='thinker')
        """
        load_kwargs = dict(
            torch_dtype="auto",
            device_map=self.device_map,
            attn_implementation=attn_implementation,
        )

        try:
            config = AutoConfig.from_pretrained(pretrained)
        except (ValueError, KeyError):
            # model_type not in CONFIG_MAPPING; try Thinker config directly
            if Qwen2_5OmniThinkerConfig is not None:
                eval_logger.info(
                    "AutoConfig failed to resolve model_type; "
                    "loading as Qwen2_5OmniThinkerConfig directly."
                )
                config = Qwen2_5OmniThinkerConfig.from_pretrained(pretrained)
            else:
                raise

        # Case 1: Thinker-only checkpoint (e.g. from lmms-engine fine-tuning)
        if (
            Qwen2_5OmniThinkerForConditionalGeneration is not None
            and Qwen2_5OmniThinkerConfig is not None
            and isinstance(config, Qwen2_5OmniThinkerConfig)
        ):
            eval_logger.info(f"Loading Thinker-only checkpoint from {pretrained}")
            model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
                pretrained, **load_kwargs
            )
            self._is_thinker_only = True
            return model

        # Case 2: Full Qwen2.5-Omni checkpoint — load thinker via
        # base_model_prefix='thinker'
        if Qwen2_5OmniThinkerForConditionalGeneration is not None:
            eval_logger.info(
                f"Loading Thinker from full Qwen2.5-Omni checkpoint: {pretrained}"
            )
            # Qwen2_5OmniThinkerForConditionalGeneration has
            # base_model_prefix='thinker', so from_pretrained will
            # auto-strip 'thinker.' prefix from checkpoint keys
            model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
                pretrained, **load_kwargs
            )
            self._is_thinker_only = True
            return model

        # Case 3: Fallback — load full model and disable talker
        eval_logger.warning(
            "Falling back to full Qwen2_5OmniForConditionalGeneration + "
            "disable_talker(). Consider upgrading transformers."
        )
        from transformers import Qwen2_5OmniForConditionalGeneration

        tp_plan = Qwen2_5OmniForConditionalGeneration._tp_plan
        Qwen2_5OmniForConditionalGeneration._tp_plan = (
            [] if tp_plan is None else tp_plan
        )
        model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            pretrained, **load_kwargs
        )
        model.disable_talker()
        self._is_thinker_only = False
        return model

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def config(self):
        return self._config

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def model(self):
        if hasattr(self, "accelerator"):
            return self.accelerator.unwrap_model(self._model)
        return self._model

    @property
    def eot_token_id(self):
        return self.tokenizer.eos_token_id

    @property
    def batch_size(self):
        return self.batch_size_per_gpu

    @property
    def device(self):
        return self._device

    @property
    def rank(self):
        return self._rank

    @property
    def world_size(self):
        return self._world_size

    # ------------------------------------------------------------------
    # Audio/Video helpers
    # ------------------------------------------------------------------

    def flatten(self, input):
        new_list = []
        for i in input:
            for j in i:
                new_list.append(j)
        return new_list

    def resample_audio(self, audio: np.ndarray, current_sample_rate: int):
        """Resample audio to 16kHz (required by Qwen2.5-Omni)."""
        if current_sample_rate != 16000:
            if isinstance(audio, np.ndarray):
                audio = librosa.resample(
                    audio, orig_sr=current_sample_rate, target_sr=16000
                ).astype(np.float32)
        return audio

    def _check_if_video_has_audio(self, video_path: str) -> bool:
        try:
            clip = VideoFileClip(video_path)
            has_audio = clip.audio is not None
            clip.close()
            return has_audio
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Internal generation helpers
    # ------------------------------------------------------------------

    def _prepare_gen_kwargs(self, gen_kwargs: dict) -> dict:
        """Fill default generation kwargs."""
        gk = dict(gen_kwargs)
        gk.pop("until", None)
        gk.setdefault("max_new_tokens", self._max_new_tokens)
        gk.setdefault("temperature", 0)
        gk.setdefault("top_p", None)
        gk.setdefault("num_beams", 1)
        return gk

    def _model_generate(
        self,
        messages: list,
        audios,
        images,
        videos,
        gen_kwargs: dict,
        use_audio: bool = False,
        video_durations: Optional[list] = None,
        video_kwargs: Optional[dict] = None,
    ) -> str:
        """
        Run a single generate() call given pre-decoded multimodal data.

        Adapts generate() parameters based on whether we loaded the Thinker
        directly or the full model with disable_talker().
        """
        text = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )

        processor_kwargs = {}
        if video_durations is not None:
            processor_kwargs["video_durations"] = video_durations
        if video_kwargs:
            processor_kwargs.update(video_kwargs)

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

        if self.device_map == "auto":
            inputs = inputs.to("cuda").to(self.model.dtype)
        else:
            inputs = inputs.to(self.model.device).to(self.model.dtype)

        gk = self._prepare_gen_kwargs(gen_kwargs)
        pad_token_id = self.tokenizer.pad_token_id
        do_sample = gk["temperature"] > 0
        temperature = gk["temperature"] if do_sample else None

        if self._is_thinker_only:
            # Thinker model: standard HuggingFace generate API
            cont = self.model.generate(
                **inputs,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=pad_token_id,
                do_sample=do_sample,
                temperature=temperature,
                top_p=gk["top_p"],
                num_beams=gk["num_beams"],
                max_new_tokens=gk["max_new_tokens"],
                use_cache=self.use_cache,
            )
        else:
            # Full model with disabled talker: wrapper-level params
            cont = self.model.generate(
                **inputs,
                return_audio=False,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=pad_token_id,
                do_sample=do_sample,
                temperature=temperature,
                top_p=gk["top_p"],
                num_beams=gk["num_beams"],
                max_new_tokens=gk["max_new_tokens"],
                use_cache=self.use_cache,
                use_audio_in_video=use_audio,
                thinker_do_sample=False,
                thinker_max_new_tokens=gk["max_new_tokens"],
            )

        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, cont)
        ]
        answers = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return answers[0] if answers else ""

    # ------------------------------------------------------------------
    # Two-stage pipeline
    # ------------------------------------------------------------------

    def _run_two_stage(
        self,
        video_path: str,
        context: str,
        gen_kwargs: dict,
    ) -> str:
        """
        Execute the full two-stage zoom-in reasoning pipeline for a single
        video + question pair.

        Phase 1 CPU cache: Stage 1 process_mm_info results are cached and
        reused in Stage 2 to avoid re-decoding the full video.

        Returns:
            When only Stage 1 runs: stage1_output (single string).
            When Stage 2 succeeds:  stage1_output + STAGE_SEPARATOR + stage2_output.
            When Stage 2 OOM:       stage1_output + STAGE_SEPARATOR + "[STAGE2_OOM]".
        """
        # ====== Probe video duration ======
        duration = _safe_video_duration_seconds(video_path)
        use_audio = self.use_audio_in_video and self._check_if_video_has_audio(
            video_path
        )

        # ====== Stage 1: Fast global scan ======
        stage1_video_dict = {
            "type": "video",
            "video": video_path,
            "fps": self.fast_fps,
            "max_pixels": self.fast_max_pixels,
            "min_pixels": self.fast_max_pixels,
            "max_frames": self.fast_max_frames,
        }
        stage1_user_content = [
            stage1_video_dict,
            {"type": "text", "text": _prepend_stage1_action(context)},
        ]

        stage1_messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": self.stage1_system_prompt}],
            },
            {"role": "user", "content": stage1_user_content},
        ]

        # Decode multimodal inputs for Stage 1 (cached for Stage 2)
        s1_mm_info = process_mm_info(
            stage1_messages,
            use_audio_in_video=use_audio,
            return_video_kwargs=True,
        )
        s1_audios, s1_images, s1_videos, s1_video_kwargs = self._split_mm_info(
            s1_mm_info
        )

        eval_logger.debug(f"[Stage 1] Video: {video_path}, duration: {duration:.1f}s")

        stage1_output = self._model_generate(
            messages=stage1_messages,
            audios=s1_audios,
            images=s1_images,
            videos=s1_videos,
            gen_kwargs=gen_kwargs,
            use_audio=use_audio,
            video_durations=[duration],
            video_kwargs=s1_video_kwargs,
        )

        eval_logger.info(f"[Stage 1 output] {stage1_output[:200]}...")

        # ====== Parse Stage 1 output ======
        is_valid, fmt_type, has_think, has_interval, has_answer = check_new_format(
            stage1_output
        )

        eval_logger.debug(
            f"[Stage 1 format] is_valid={is_valid}, fmt_type={fmt_type}, "
            f"has_think={has_think}, has_interval={has_interval}, "
            f"has_answer={has_answer}"
        )

        # Lenient Stage 2 trigger for evaluation:
        # The strict INTERVAL_FORMAT_PATTERN requires the ENTIRE output to be
        # exactly <think>...</think><interval>[s,e]</interval>.  RL-trained
        # models often produce extra text, both interval+answer tags, or
        # slightly non-canonical formats that fail the strict check but still
        # clearly express zoom-in intent via <interval> tags.
        # For eval, trigger Stage 2 whenever parseable interval content exists.
        should_zoom = is_valid and fmt_type == "interval"

        if not should_zoom and has_interval:
            eval_logger.info(
                f"[Stage 1] Strict format check failed "
                f"(is_valid={is_valid}, fmt_type={fmt_type}, "
                f"has_answer={has_answer}) but <interval> tag found — "
                f"proceeding with lenient zoom-in."
            )
            should_zoom = True

        if not should_zoom:
            lenient = self._extract_interval_lenient(stage1_output)
            if lenient:
                eval_logger.info(
                    f"[Stage 1] Standard checks failed but lenient extraction "
                    f"found interval {lenient[0]} — proceeding."
                )
                should_zoom = True

        if not should_zoom:
            eval_logger.info("[Stage 1] No zoom-in requested, returning direct answer.")
            return stage1_output

        # Extract interval (try standard first, then lenient)
        intervals = extract_interval_content(stage1_output)
        if not intervals:
            intervals = self._extract_interval_lenient(stage1_output)
        if not intervals:
            eval_logger.warning(
                "[Stage 1] Interval tag detected but no parseable interval."
            )
            return stage1_output

        interval = _validate_interval(intervals[0], duration)
        if interval is None:
            eval_logger.warning(
                f"[Stage 1] Invalid interval {intervals[0]} "
                f"for duration {duration:.1f}s"
            )
            return stage1_output

        interval_start, interval_end = interval
        eval_logger.info(
            f"[Stage 2] Zooming in: [{interval_start:.1f}, {interval_end:.1f}]s"
        )

        # ====== Stage 2: Zoom-in (policy-based) ======
        (
            stage2_user_content,
            s2_audios,
            s2_images,
            s2_videos,
            s2_video_kwargs,
            stage2_mode,
            clip_len,
            audio_len,
            effective_fps,
        ) = self._prepare_stage2_zoom_mm(
            video_path=video_path,
            interval_start=interval_start,
            interval_end=interval_end,
            use_audio=use_audio,
        )
        eval_logger.info(
            f"[Stage 2 policy] mode={stage2_mode} "
            f"clip_len={clip_len:.2f}s audio_len={audio_len:.2f}s "
            f"effective_fps={effective_fps:.3f}"
        )

        # Build full multi-turn conversation
        full_messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": self.stage2_system_prompt}],
            },
            {"role": "user", "content": stage1_user_content},
            {
                "role": "assistant",
                "content": [{"type": "text", "text": stage1_output}],
            },
            {"role": "user", "content": stage2_user_content},
        ]

        # Stage2 mm has already been prepared by policy helper.

        # Merge: Stage 1 cached mm data + Stage 2 zoom-in mm data
        merged_audios = self._merge_mm_list(s1_audios, s2_audios)
        merged_images = self._merge_mm_list(s1_images, s2_images)
        merged_videos = self._merge_mm_list(s1_videos, s2_videos)
        merged_video_kwargs = self._merge_video_kwargs(s1_video_kwargs, s2_video_kwargs)

        # Video durations for TimeAnchor: [full video, zoom clip]
        zoom_duration = interval_end - interval_start
        video_durations = [duration, zoom_duration]

        # Reclaim GPU memory held by PyTorch CUDA allocator from Stage 1
        # generate().  Stage 2 does a fresh generate() and cannot reuse
        # Stage 1 KV cache anyway (independent model.generate calls).
        torch.cuda.empty_cache()

        try:
            stage2_output = self._model_generate(
                messages=full_messages,
                audios=merged_audios,
                images=merged_images,
                videos=merged_videos,
                gen_kwargs=gen_kwargs,
                use_audio=use_audio,
                video_durations=video_durations,
                video_kwargs=merged_video_kwargs,
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            eval_logger.warning(
                f"[Stage 2] OOM during generation "
                f"(interval=[{interval_start:.1f}, {interval_end:.1f}]). "
                f"Falling back to Stage 1 answer extraction."
            )
            return f"{stage1_output}{STAGE_SEPARATOR}[STAGE2_OOM]"

        eval_logger.info(f"[Stage 2 output] {stage2_output[:200]}...")

        return f"{stage1_output}{STAGE_SEPARATOR}{stage2_output}"

    @staticmethod
    def _extract_interval_lenient(text: str) -> list:
        """Lenient interval extraction: match <interval>...</interval> with any
        numeric content, without requiring strict [N, M] bracket format."""
        import re as _re

        intervals = []
        for m in _re.finditer(r"<interval>(.*?)</interval>", text, _re.DOTALL):
            numbers = _re.findall(r"[\d.]+", m.group(1))
            if len(numbers) >= 2:
                try:
                    start, end = float(numbers[0]), float(numbers[1])
                    if end > start:
                        intervals.append([start, end])
                except ValueError:
                    continue
        return intervals

    @staticmethod
    def _merge_mm_list(list_a, list_b):
        """Merge two multimodal data lists (either could be None)."""
        if list_a is None and list_b is None:
            return None
        a = list_a if list_a is not None else []
        b = list_b if list_b is not None else []
        merged = list(a) + list(b)
        return merged if merged else None

    @staticmethod
    def _split_mm_info(mm_info):
        """Normalize process_mm_info output to 4-tuple with video_kwargs."""
        if not isinstance(mm_info, tuple):
            raise ValueError("process_mm_info output must be a tuple")
        if len(mm_info) == 4:
            audios, images, videos, video_kwargs = mm_info
            return audios, images, videos, video_kwargs or {}
        if len(mm_info) == 3:
            audios, images, videos = mm_info
            return audios, images, videos, {}
        raise ValueError(
            f"Unexpected process_mm_info output length: {len(mm_info)}; expected 3 or 4"
        )

    @staticmethod
    def _merge_video_kwargs(kwargs_a: Optional[dict], kwargs_b: Optional[dict]) -> dict:
        """Merge two video kwargs dicts, concatenating list values."""
        merged = {}
        for src in (kwargs_a or {}, kwargs_b or {}):
            for key, value in src.items():
                if isinstance(value, list):
                    existing = merged.get(key)
                    if isinstance(existing, list):
                        merged[key] = existing + list(value)
                    else:
                        merged[key] = list(value)
                else:
                    merged[key] = value
        return merged

    def _prepare_stage2_zoom_mm(
        self,
        video_path: str,
        interval_start: float,
        interval_end: float,
        use_audio: bool,
    ):
        """
        Prepare stage2 zoom clip multimodal inputs.

        Policy:
        - short clip (<=60s): passthrough path + video_start/video_end
        - long clip (>60s): runtime preprocess path
          video keeps full interval visual coverage (<=60 frames),
          audio is capped to first 60s from interval_start.
        """
        clip_len = max(float(interval_end) - float(interval_start), 0.0)
        stage2_text = _append_stage2_action(
            f"Zoom-in video clip [{interval_start:.1f}, {interval_end:.1f}] seconds:"
        )

        if (clip_len <= float(STAGE2_SHORT_THRESHOLD_SEC)) or (not use_audio):
            stage2_user_content = [
                {"type": "text", "text": stage2_text},
                {
                    "type": "video",
                    "video": video_path,
                    "video_start": float(interval_start),
                    "video_end": float(interval_end),
                    "fps": self.slow_fps,
                    "max_pixels": self.slow_max_pixels,
                    "min_pixels": self.slow_max_pixels,
                    "max_frames": self.slow_max_frames,
                },
            ]
            s2_mm_info = process_mm_info(
                [{"role": "user", "content": stage2_user_content}],
                use_audio_in_video=use_audio,
                return_video_kwargs=True,
            )
            s2_audios, s2_images, s2_videos, s2_video_kwargs = self._split_mm_info(
                s2_mm_info
            )
            return (
                stage2_user_content,
                s2_audios,
                s2_images,
                s2_videos,
                s2_video_kwargs,
                "passthrough",
                clip_len,
                clip_len,
                float(self.slow_fps),
            )

        pre_stage2_content = [
            {
                "type": "video",
                "video": video_path,
                "video_start": float(interval_start),
                "video_end": float(interval_end),
                "fps": self.slow_fps,
                "max_pixels": self.slow_max_pixels,
                "min_pixels": self.slow_max_pixels,
                "max_frames": self.slow_max_frames,
            }
        ]
        pre_mm_info = process_mm_info(
            [{"role": "user", "content": pre_stage2_content}],
            use_audio_in_video=False,
            return_video_kwargs=True,
        )
        _, s2_images, pre_videos, pre_video_kwargs = self._split_mm_info(pre_mm_info)
        if not pre_videos:
            raise RuntimeError("runtime preprocess returned no stage2 video tensor")

        stage2_video_tensor = pre_videos[0]
        fps_val = pre_video_kwargs.get("fps", self.slow_fps)
        if isinstance(fps_val, list):
            effective_fps = float(fps_val[0]) if fps_val else float(self.slow_fps)
        else:
            effective_fps = float(fps_val)

        audio_len = min(float(STAGE2_AUDIO_MAX_SEC), clip_len)
        stage2_audio, _ = librosa.load(
            video_path,
            sr=16000,
            offset=float(interval_start),
            duration=float(audio_len),
        )
        if stage2_audio.ndim > 1:
            stage2_audio = np.mean(stage2_audio, axis=0)
        stage2_audio = stage2_audio.astype(np.float32, copy=False)

        stage2_video_item = {
            "type": "video",
            "video": stage2_video_tensor,
            "fps": effective_fps,
            "max_frames": int(self.slow_max_frames),
        }
        stage2_user_content = [
            {"type": "text", "text": stage2_text},
            stage2_video_item,
        ]

        s2_video_kwargs = {"fps": [effective_fps]}

        return (
            stage2_user_content,
            [stage2_audio],
            s2_images,
            [stage2_video_tensor],
            s2_video_kwargs,
            "runtime_tensor_audio",
            clip_len,
            audio_len,
            effective_fps,
        )

    # ------------------------------------------------------------------
    # Single-stage fallback
    # ------------------------------------------------------------------

    def _run_single_stage(
        self,
        video_path: str,
        context: str,
        gen_kwargs: dict,
    ) -> str:
        """Single-stage video generation."""
        duration = _safe_video_duration_seconds(video_path)
        use_audio = self.use_audio_in_video and self._check_if_video_has_audio(
            video_path
        )

        message = [
            {
                "role": "system",
                "content": [{"type": "text", "text": self.stage2_system_prompt}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": video_path},
                    {"type": "text", "text": context},
                ],
            },
        ]

        mm_info = process_mm_info(
            message,
            use_audio_in_video=use_audio,
            return_video_kwargs=True,
        )
        audios, images, videos, video_kwargs = self._split_mm_info(mm_info)

        return self._model_generate(
            messages=message,
            audios=audios,
            images=images,
            videos=videos,
            gen_kwargs=gen_kwargs,
            use_audio=use_audio,
            video_durations=[duration],
            video_kwargs=video_kwargs,
        )

    # ------------------------------------------------------------------
    # Main entry point: generate_until
    # ------------------------------------------------------------------

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        raise NotImplementedError(
            "Loglikelihood is not implemented for Qwen2_5_OmniTwoStage"
        )

    def generate_until(self, requests: List[Instance]) -> List[str]:
        res = []

        def _collate(x):
            toks = self.tokenizer.encode(x[0])
            return -len(toks), x[0]

        pbar = tqdm(
            total=len(requests),
            disable=(self.rank != 0),
            desc="Two-Stage Responding",
        )

        re_ords = utils.Collator(
            [reg.args for reg in requests], _collate, grouping=True
        )
        chunks = re_ords.get_batched(n=self.batch_size, batch_fn=None)

        for chunk in chunks:
            contexts, all_gen_kwargs, doc_to_visual, doc_id, task, split = zip(*chunk)
            task = task[0]
            split = split[0]
            visuals = [
                doc_to_visual[0](self.task_dict[task][split][ids]) for ids in doc_id
            ]
            visuals = self.flatten(visuals)

            gen_kwargs = dict(all_gen_kwargs[0])
            if "until" in gen_kwargs:
                gen_kwargs.pop("until")

            for i, context in enumerate(contexts):
                visual = visuals[i] if i < len(visuals) else None

                try:
                    answer = self._process_single_request(visual, context, gen_kwargs)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    eval_logger.error(
                        f"[OOM] CUDA OOM for doc {doc_id[i] if i < len(doc_id) else '?'}. "
                        f"Returning empty after cache clear."
                    )
                    answer = ""
                except Exception as e:
                    eval_logger.error(f"Error processing request: {e}")
                    import traceback

                    traceback.print_exc()
                    answer = ""

                res.append(answer)
                self.cache_hook.add_partial(
                    "generate_until", (context, gen_kwargs), answer
                )
                pbar.update(1)

        res = re_ords.get_original(res)
        pbar.close()
        return res

    def _process_single_request(self, visual, context: str, gen_kwargs: dict) -> str:
        """
        Route a single request through either the two-stage or single-stage
        pipeline depending on the input type and configuration.
        """
        # Video input -> two-stage pipeline
        if (
            self.use_two_stage
            and isinstance(visual, str)
            and visual.endswith((".mp4", ".avi", ".mov", ".mkv", ".MP4"))
        ):
            return self._run_two_stage(visual, context, gen_kwargs)

        # Video input but two-stage disabled -> single-stage
        if isinstance(visual, str) and visual.endswith(
            (".mp4", ".avi", ".mov", ".mkv", ".MP4")
        ):
            return self._run_single_stage(visual, context, gen_kwargs)

        # Non-video input (image, audio, etc.)
        return self._run_non_video(visual, context, gen_kwargs)

    def _run_non_video(self, visual, context: str, gen_kwargs: dict) -> str:
        """Handle non-video inputs (images, audio)."""
        message = [
            {
                "role": "system",
                "content": [{"type": "text", "text": self.stage2_system_prompt}],
            },
        ]

        current_use_audio = False

        if visual is None:
            message.append(
                {
                    "role": "user",
                    "content": [{"type": "text", "text": context}],
                }
            )
        elif isinstance(visual, Image.Image):
            message.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": visual},
                        {"type": "text", "text": context},
                    ],
                }
            )
        elif isinstance(visual, (list, tuple)) and all(
            isinstance(v, Image.Image) for v in visual
        ):
            content = [{"type": "image", "image": v} for v in visual]
            content.append({"type": "text", "text": context})
            message.append({"role": "user", "content": content})
        elif isinstance(visual, dict):
            current_use_audio = True
            audio = self.resample_audio(visual["array"], visual["sampling_rate"])
            audio_splits = split_audio(audio, 4800000)
            content = [{"type": "audio", "audio": chunk} for chunk in audio_splits]
            content.append({"type": "text", "text": context})
            message.append({"role": "user", "content": content})
        elif isinstance(visual, (list, tuple)) and all(
            isinstance(v, dict) for v in visual
        ):
            current_use_audio = True
            content = []
            for v in visual:
                audio = self.resample_audio(v["array"], v["sampling_rate"])
                audio_splits = split_audio(audio, 4800000)
                for chunk in audio_splits:
                    content.append({"type": "audio", "audio": chunk})
            content.append({"type": "text", "text": context})
            message.append({"role": "user", "content": content})
        else:
            eval_logger.warning(f"Unknown visual type: {type(visual)}, using text-only")
            message.append(
                {
                    "role": "user",
                    "content": [{"type": "text", "text": context}],
                }
            )

        audios, images, videos = process_mm_info(
            message, use_audio_in_video=current_use_audio
        )

        return self._model_generate(
            messages=message,
            audios=audios,
            images=images,
            videos=videos,
            gen_kwargs=gen_kwargs,
            use_audio=current_use_audio,
        )

    def generate_until_multi_round(self, requests) -> List[str]:
        raise NotImplementedError(
            "Two-stage reasoning is handled internally in generate_until. "
            "Use output_type: generate_until in task configs."
        )
