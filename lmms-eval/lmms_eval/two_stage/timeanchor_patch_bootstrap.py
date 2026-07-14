"""
用途: 在 lmms-eval 侧引导加载 TimeAnchor monkey patch。

主要逻辑:
- 为 monorepo 场景探测并补充 lmms-engine/open_r1 的可导入路径
- 优先应用 SFT patch，再回退 RL patch
- 默认启用 TIMEANCHOR_SKIP_EMPTY_CHUNKS 以跳过空 chunk

输入:
- enabled: 是否启用 patch 引导（默认 True）
- repo_root: 可选 monorepo 根目录（测试注入）

输出:
- str: "sft" | "rl" | "disabled"
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Optional


_SFT_PATCH_MODULE = "lmms_engine.models.qwen2_5_omni.timeanchor_patch"
_RL_PATCH_MODULE = "open_r1.trainer.monkey_patches"


def discover_monorepo_patch_paths(repo_root: Optional[Path] = None) -> list[str]:
    """Discover candidate source roots for monorepo patch modules."""
    root = repo_root or Path(__file__).resolve().parents[3]
    candidates = [
        root / "lmms-engine" / "src",
        root / "src" / "r1-v" / "src",
    ]
    return [str(path) for path in candidates if path.is_dir()]


def _ensure_monorepo_paths() -> None:
    for path in discover_monorepo_patch_paths():
        if path not in sys.path:
            sys.path.insert(0, path)


def _apply_sft_patch() -> None:
    module = importlib.import_module(_SFT_PATCH_MODULE)
    apply_fn = getattr(module, "apply_timeanchor_patch")
    apply_fn()


def _apply_rl_patch() -> None:
    module = importlib.import_module(_RL_PATCH_MODULE)
    apply_fn = getattr(module, "apply_all_patches")
    apply_fn()


def bootstrap_timeanchor_patch(enabled: bool = True) -> str:
    """Apply TimeAnchor monkey patches with SFT-first fallback strategy."""
    if not enabled:
        return "disabled"

    os.environ.setdefault("TIMEANCHOR_SKIP_EMPTY_CHUNKS", "1")
    _ensure_monorepo_paths()

    errors: list[str] = []

    try:
        _apply_sft_patch()
        return "sft"
    except Exception as exc:  # noqa: BLE001 - keep root cause in message
        errors.append(f"{_SFT_PATCH_MODULE}: {exc!r}")

    try:
        _apply_rl_patch()
        return "rl"
    except Exception as exc:  # noqa: BLE001 - keep root cause in message
        errors.append(f"{_RL_PATCH_MODULE}: {exc!r}")

    details = " | ".join(errors)
    raise RuntimeError(
        "TimeAnchor patch bootstrap failed. "
        "Tried SFT then RL patch, but both failed. "
        f"Details: {details}"
    )
