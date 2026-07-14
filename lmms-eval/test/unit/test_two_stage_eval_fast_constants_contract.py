"""
用途: 校验 lmms-eval 的 two-stage eval fast 默认预算常量。

主要逻辑:
- 动态加载评测侧 two-stage 常量模块
- 断言 fast/slow stage 的关键默认值符合当前契约

输入:
- 无

输出:
- unittest 断言结果
"""

import importlib.util
import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_module(module_name: str, rel_path: str):
    module_path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


class TestTwoStageEvalFastConstantsContract(unittest.TestCase):
    def test_eval_fast_stage_budget_defaults(self):
        eval_mod = _load_module(
            "eval_two_stage_constants_contract",
            "lmms-eval/lmms_eval/two_stage/constants.py",
        )

        expected = {
            "FAST_FRAME_TOKEN": 64,
            "FAST_MAX_FRAMES": 512,
            "FAST_VIDEO_MAX_PIXELS": 50176,
            "FAST_FPS": 1,
            "SLOW_FRAME_TOKEN": 128,
            "SLOW_MAX_FRAMES": 60,
            "SLOW_VIDEO_MAX_PIXELS": 100352,
            "SLOW_FPS": 2,
        }

        for key, value in expected.items():
            self.assertEqual(getattr(eval_mod, key), value, f"{eval_mod.__name__}.{key}")


if __name__ == "__main__":
    unittest.main()
