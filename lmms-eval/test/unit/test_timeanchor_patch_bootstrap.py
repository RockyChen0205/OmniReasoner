"""
用途: 验证 TimeAnchor monkey patch 在 eval 侧的引导加载策略。

主要逻辑:
- 优先加载并调用 lmms_engine 的 SFT patch
- SFT 不可用时回退调用 open_r1 的 RL patch
- 默认启用 TIMEANCHOR_SKIP_EMPTY_CHUNKS，且两路都失败时抛出明确错误

输入:
- 无（通过 mock importlib 与环境变量进行单元测试）

输出:
- unittest 断言结果
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from lmms_eval.two_stage.timeanchor_patch_bootstrap import (
    bootstrap_timeanchor_patch,
    discover_monorepo_patch_paths,
)


class TestTimeAnchorPatchBootstrap(unittest.TestCase):
    def test_discover_monorepo_patch_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            sft_path = root / "lmms-engine" / "src"
            rl_path = root / "src" / "r1-v" / "src"
            sft_path.mkdir(parents=True)
            rl_path.mkdir(parents=True)

            found = discover_monorepo_patch_paths(root)

        self.assertEqual(found, [str(sft_path), str(rl_path)])

    def test_prefers_sft_patch(self) -> None:
        sft_module = ModuleType("sft")
        sft_called = {"ok": False}

        def _apply_sft() -> None:
            sft_called["ok"] = True

        sft_module.apply_timeanchor_patch = _apply_sft

        with patch(
            "lmms_eval.two_stage.timeanchor_patch_bootstrap.importlib.import_module",
            return_value=sft_module,
        ) as mocked_import:
            with patch.dict(os.environ, {}, clear=True):
                result = bootstrap_timeanchor_patch()
                env_value = os.environ.get("TIMEANCHOR_SKIP_EMPTY_CHUNKS")

        self.assertEqual(result, "sft")
        self.assertTrue(sft_called["ok"])
        self.assertEqual(env_value, "1")
        mocked_import.assert_called_once_with(
            "lmms_engine.models.qwen2_5_omni.timeanchor_patch"
        )

    def test_fallback_to_rl_patch_when_sft_unavailable(self) -> None:
        rl_module = ModuleType("rl")
        rl_called = {"ok": False}

        def _apply_all() -> None:
            rl_called["ok"] = True

        rl_module.apply_all_patches = _apply_all

        def _import_side_effect(name: str) -> ModuleType:
            if name == "lmms_engine.models.qwen2_5_omni.timeanchor_patch":
                raise ModuleNotFoundError(name)
            if name == "open_r1.trainer.monkey_patches":
                return rl_module
            raise AssertionError(f"unexpected import: {name}")

        with patch(
            "lmms_eval.two_stage.timeanchor_patch_bootstrap.importlib.import_module",
            side_effect=_import_side_effect,
        ):
            with patch.dict(os.environ, {}, clear=True):
                result = bootstrap_timeanchor_patch()
                env_value = os.environ.get("TIMEANCHOR_SKIP_EMPTY_CHUNKS")

        self.assertEqual(result, "rl")
        self.assertTrue(rl_called["ok"])
        self.assertEqual(env_value, "1")

    def test_raise_clear_error_when_both_unavailable(self) -> None:
        with patch(
            "lmms_eval.two_stage.timeanchor_patch_bootstrap.importlib.import_module",
            side_effect=ModuleNotFoundError("missing"),
        ):
            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(RuntimeError) as ctx:
                    bootstrap_timeanchor_patch()

        message = str(ctx.exception)
        self.assertIn("TimeAnchor patch bootstrap failed", message)
        self.assertIn("lmms_engine.models.qwen2_5_omni.timeanchor_patch", message)
        self.assertIn("open_r1.trainer.monkey_patches", message)


if __name__ == "__main__":
    unittest.main()
