"""
Purpose: Launch GRPO training as the sole entry point for the unified dataset.

Main logic:
- Define unified-only script arguments
- Load unified JSON/JSONL as an RL training dataset
- Build GRPOTrainer and execute train / save / push_to_hub

Input:
- --unified_dataset_path: Unified v1 dataset path
- --reward_funcs: List of reward functions, defaults to accuracy/format/tool

Output:
- Training artifacts saved to output_dir
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

def accuracy_reward(rewards, **kwargs):
    """Pass-through placeholder so trainer can identify `accuracy_reward` by name."""
    return rewards


def format_reward(rewards, **kwargs):
    """Pass-through placeholder so trainer can identify `format_reward` by name."""
    return rewards


def tool_reward(rewards, **kwargs):
    """Pass-through placeholder so trainer can identify `tool_reward` by name."""
    return rewards


def time_reward(rewards, **kwargs):
    """Pass-through placeholder so trainer can identify `time_reward` by name."""
    return rewards


reward_funcs_registry = {
    "accuracy": accuracy_reward,
    "format": format_reward,
    "tool": tool_reward,
    "time": time_reward,
}


def _env_flag(name: str, default: str = "0") -> bool:
    value = str(os.getenv(name, default)).strip().lower()
    return value in {"1", "true", "yes", "y", "on"}


@dataclass
class GRPOScriptArguments:
    reward_funcs: list[str] = field(
        default_factory=lambda: ["accuracy", "format", "tool"],
        metadata={
            "help": "List of reward functions. Supported values: 'accuracy', 'format', 'tool', 'time'."
        },
    )
    unified_dataset_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to unified dataset (v1 JSON/JSONL)."},
    )
    use_audio_in_video: Optional[bool] = field(
        default=True,
        metadata={"help": "Whether to use audio in video for Omni model."},
    )
    thinker_max_new_tokens: int = field(
        default=1024,
        metadata={
            "help": "Upper bound for Omni thinker tokens during generation."
        },
    )
    open_ended_judge_api_key: Optional[str] = field(
        default=None,
        metadata={
            "help": "API key for open-ended LLM judge. Defaults to OPEN_ENDED_JUDGE_API_KEY, DEEPSEEK_API_KEY, or COMPASS_API_KEY."
        },
    )
    open_ended_judge_base_url: str = field(
        default_factory=lambda: os.environ.get(
            "OPEN_ENDED_JUDGE_BASE_URL",
            os.environ.get(
                "JUDGE_BASE_URL",
                os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
            ),
        ),
        metadata={"help": "OpenAI-compatible base URL for open-ended LLM judge."},
    )
    open_ended_judge_model: str = field(
        default_factory=lambda: os.environ.get(
            "OPEN_ENDED_JUDGE_MODEL",
            os.environ.get("JUDGE_MODEL", "deepseek-v4-flash"),
        ),
        metadata={"help": "Model name for open-ended LLM judge."},
    )
    open_ended_judge_timeout_s: float = field(
        default=120.0,
        metadata={"help": "Timeout in seconds for each open-ended judge request."},
    )
    open_ended_judge_max_retries: int = field(
        default=2,
        metadata={"help": "Retry count for open-ended judge requests."},
    )
    protocol_health_gate: bool = field(
        default_factory=lambda: _env_flag("PROTOCOL_HEALTH_GATE", "0"),
        metadata={
            "help": "Whether to zero all rewards when completion protocol health is major/fatal."
        },
    )
    protocol_health_use_llm: bool = field(
        default_factory=lambda: _env_flag("PROTOCOL_HEALTH_USE_LLM", "0"),
        metadata={
            "help": "Whether protocol health gate may call the OpenAI-compatible DeepSeek judge."
        },
    )
    protocol_health_judge_api_key: Optional[str] = field(
        default=None,
        metadata={
            "help": "API key for protocol health judge. Defaults to PROTOCOL_HEALTH_JUDGE_API_KEY or DEEPSEEK_API_KEY."
        },
    )
    protocol_health_judge_base_url: str = field(
        default_factory=lambda: os.environ.get(
            "PROTOCOL_HEALTH_JUDGE_BASE_URL",
            os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
        ),
        metadata={"help": "OpenAI-compatible base URL for protocol health judge."},
    )
    protocol_health_judge_model: str = field(
        default_factory=lambda: os.environ.get(
            "PROTOCOL_HEALTH_JUDGE_MODEL", "deepseek-v4-flash"
        ),
        metadata={"help": "Model name for protocol health judge."},
    )
    protocol_health_judge_timeout_s: float = field(
        default=60.0,
        metadata={"help": "Timeout in seconds for each protocol health judge request."},
    )
    protocol_health_judge_max_retries: int = field(
        default=1,
        metadata={"help": "Retry count for protocol health judge requests."},
    )


def main(script_args, training_args, model_args):
    from trl import get_peft_config

    try:
        from trainer import GRPOTrainer
        from unified_dataset import UnifiedDataset
    except Exception:  # pragma: no cover
        from open_r1.trainer import GRPOTrainer
        from open_r1.unified_dataset import UnifiedDataset

    if GRPOTrainer is None:
        raise ImportError("GRPOTrainer is unavailable in the current environment.")

    if not script_args.unified_dataset_path:
        raise ValueError("`--unified_dataset_path` is required.")

    unsupported = [
        func for func in script_args.reward_funcs if func not in reward_funcs_registry
    ]
    if unsupported:
        raise ValueError(
            f"Unsupported reward functions: {unsupported}. "
            "Only ['accuracy', 'format', 'tool', 'time'] are allowed."
        )

    reward_funcs = [reward_funcs_registry[func] for func in script_args.reward_funcs]
    dataset = UnifiedDataset(
        dataset_path=script_args.unified_dataset_path,
        random_seed=training_args.seed if training_args.seed is not None else 42,
    )
    print(f"Using unified dataset with {len(dataset)} samples")

    trainer = GRPOTrainer(
        model=model_args.model_name_or_path,
        reward_funcs=reward_funcs,
        args=training_args,
        script_args=script_args,
        train_dataset=dataset,
        eval_dataset=None,
        peft_config=get_peft_config(model_args),
        attn_implementation=model_args.attn_implementation,
        freeze_vision_modules=model_args.freeze_vision_modules,
    )

    if training_args.resume_from_checkpoint is not None:
        from transformers.trainer_utils import get_last_checkpoint

        checkpoint = get_last_checkpoint(training_args.output_dir)
        trainer.train(resume_from_checkpoint=checkpoint)
    else:
        trainer.train()

    trainer.save_model(training_args.output_dir)
    if training_args.push_to_hub:
        trainer.push_to_hub(dataset_name=script_args.unified_dataset_path)


if __name__ == "__main__":
    from trl import GRPOConfig, ModelConfig, TrlParser

    @dataclass
    class OmniGRPOConfig(GRPOConfig):
        log_completions: bool = field(
            default=_env_flag("GRPO_LOG_COMPLETIONS", "1"),
            metadata={
                "help": "Whether to log prompt/completion pairs to W&B during training."
            },
        )
        print_completions: bool = field(
            default=_env_flag("GRPO_PRINT_COMPLETIONS", "0"),
            metadata={
                "help": "Whether to print prompt/completion samples to local stdout. Disabled by default because long multimodal rollouts can block stdout/tee logging."
            },
        )

    @dataclass
    class GRPOModelConfig(ModelConfig):
        freeze_vision_modules: bool = False

    try:
        parser = TrlParser((GRPOScriptArguments, OmniGRPOConfig, GRPOModelConfig))
    except TypeError:
        parser = TrlParser(GRPOScriptArguments, OmniGRPOConfig, GRPOModelConfig)
    script_args, training_args, model_args = parser.parse_args_and_config()
    main(script_args, training_args, model_args)
