"""
用途: 校验 two-stage eval 的 stage1 interval validate 收口规则。

主要逻辑:
- 提取 `_validate_interval()` 并执行真实函数体
- 校验反序交换、越界裁边、短区间扩到 4s
- 校验超长区间不再做居中裁短

输入:
- 目标源码文件: `lmms_eval/models/simple/qwen2_5_omni_two_stage.py`

输出:
- unittest 断言结果
"""

from __future__ import annotations

import ast
import types
import unittest
from pathlib import Path


TARGET_FILE = Path("lmms_eval/models/simple/qwen2_5_omni_two_stage.py")


class _DummyLogger:
    def debug(self, *_args, **_kwargs) -> None:
        return None


def _load_validate_interval():
    source = TARGET_FILE.read_text(encoding="utf-8")
    module = ast.parse(source)
    fn_node = None
    for node in module.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_validate_interval":
            fn_node = node
            break
    if fn_node is None:
        raise AssertionError("_validate_interval not found")

    mod = ast.Module(body=[fn_node], type_ignores=[])
    ast.fix_missing_locations(mod)
    ns = {
        "Optional": __import__("typing").Optional,
        "eval_logger": _DummyLogger(),
    }
    code = compile(mod, str(TARGET_FILE), "exec")
    exec(code, ns, ns)
    return ns["_validate_interval"]


class TestTwoStageIntervalValidateContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.validate_interval = staticmethod(_load_validate_interval())

    def test_short_interval_expands_to_four_seconds(self) -> None:
        got = self.validate_interval([10.0, 11.0], duration=100.0)
        self.assertEqual(got, [8.5, 12.5])

    def test_short_interval_near_start_expands_without_negative(self) -> None:
        got = self.validate_interval([0.2, 1.0], duration=100.0)
        self.assertEqual(got, [0.0, 4.0])

    def test_reversed_interval_is_swapped(self) -> None:
        got = self.validate_interval([12.0, 8.0], duration=100.0)
        self.assertEqual(got, [8.0, 12.0])

    def test_out_of_bounds_interval_is_clamped_to_duration(self) -> None:
        got = self.validate_interval([98.0, 99.0], duration=100.0)
        self.assertEqual(got, [96.0, 100.0])

    def test_long_interval_is_kept_not_center_clamped(self) -> None:
        got = self.validate_interval([100.0, 900.0], duration=1000.0)
        self.assertEqual(got, [100.0, 900.0])

    def test_negative_interval_is_rejected(self) -> None:
        got = self.validate_interval([-1.0, 5.0], duration=100.0)
        self.assertIsNone(got)


if __name__ == "__main__":
    unittest.main()
