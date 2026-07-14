"""
用途: 约束 VideoMME 抽取口径的最小契约。

主要逻辑:
- 校验抽取函数存在并保持向后兼容入口
- 校验 process_results 输出保留核心评分字段

输入:
- `videomme` 模型输出文本（含/不含 `<answer>` 标签）

输出:
- unittest 断言结果
"""

from __future__ import annotations

import ast
import unittest
from pathlib import Path


TARGET_FILE = Path("lmms_eval/tasks/videomme/utils.py")


def _find_function(module: ast.Module, name: str) -> ast.FunctionDef:
    for node in module.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"Function not found: {name}")


def _collect_string_keys_from_dict_literals(node: ast.AST) -> set[str]:
    keys: set[str] = set()
    for child in ast.walk(node):
        if not isinstance(child, ast.Dict):
            continue
        for key in child.keys:
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                keys.add(key.value)
    return keys


class TestVideommeExtractorContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        source = TARGET_FILE.read_text(encoding="utf-8")
        cls.module = ast.parse(source)

    def test_extractor_function_exists(self) -> None:
        _find_function(self.module, "extract_characters_regex")

    def test_process_results_contains_core_fields(self) -> None:
        fn = _find_function(self.module, "videomme_process_results")
        keys = _collect_string_keys_from_dict_literals(fn)

        self.assertIn("pred_answer", keys)
        self.assertIn("score", keys)


if __name__ == "__main__":
    unittest.main()
