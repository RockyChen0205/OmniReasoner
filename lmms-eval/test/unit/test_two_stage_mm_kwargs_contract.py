"""
用途: 约束 two-stage eval 的多模态参数透传契约。

主要逻辑:
- 校验 single-stage 路径显式请求 `return_video_kwargs=True`
- 校验 single-stage 调用 `_model_generate` 时传递 `video_durations` 与 `video_kwargs`
- 校验 two-stage 的两次 `process_mm_info` 都请求 `return_video_kwargs=True`

输入:
- 目标源码文件: `lmms_eval/models/simple/qwen2_5_omni_two_stage.py`

输出:
- unittest 断言结果
"""

from __future__ import annotations

import ast
import unittest
from pathlib import Path


TARGET_FILE = Path("lmms_eval/models/simple/qwen2_5_omni_two_stage.py")


def _is_true_constant(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is True


def _is_name(node: ast.AST, expected: str) -> bool:
    return isinstance(node, ast.Name) and node.id == expected


class TestTwoStageMmKwargsContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        source = TARGET_FILE.read_text(encoding="utf-8")
        cls.module = ast.parse(source)

    def _find_function(self, name: str) -> ast.FunctionDef:
        for node in self.module.body:
            if isinstance(node, ast.ClassDef) and node.name == "Qwen2_5_OmniTwoStage":
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == name:
                        return item
        self.fail(f"Function not found: {name}")

    def test_single_stage_requests_video_kwargs(self) -> None:
        fn = self._find_function("_run_single_stage")
        matched = False
        for node in ast.walk(fn):
            if not isinstance(node, ast.Call):
                continue
            if not isinstance(node.func, ast.Name) or node.func.id != "process_mm_info":
                continue
            kw = {k.arg: k.value for k in node.keywords if k.arg is not None}
            if _is_true_constant(kw.get("return_video_kwargs")):
                matched = True
        self.assertTrue(
            matched, "single-stage process_mm_info must set return_video_kwargs=True"
        )

    def test_single_stage_passes_duration_and_video_kwargs(self) -> None:
        fn = self._find_function("_run_single_stage")
        matched = False
        for node in ast.walk(fn):
            if not isinstance(node, ast.Call):
                continue
            if not isinstance(node.func, ast.Attribute):
                continue
            if (
                not isinstance(node.func.value, ast.Name)
                or node.func.value.id != "self"
            ):
                continue
            if node.func.attr != "_model_generate":
                continue
            kw = {k.arg: k.value for k in node.keywords if k.arg is not None}
            has_duration = isinstance(kw.get("video_durations"), ast.List)
            has_kwargs = _is_name(kw.get("video_kwargs"), "video_kwargs")
            if has_duration and has_kwargs:
                matched = True
        self.assertTrue(
            matched,
            "single-stage _model_generate must pass video_durations and video_kwargs",
        )

    def test_two_stage_requests_video_kwargs_for_all_decode_sites(self) -> None:
        target_names = {"_run_two_stage", "_prepare_stage2_zoom_mm"}
        count = 0
        for class_node in self.module.body:
            if not isinstance(class_node, ast.ClassDef):
                continue
            if class_node.name != "Qwen2_5_OmniTwoStage":
                continue
            for fn in class_node.body:
                if not isinstance(fn, ast.FunctionDef):
                    continue
                if fn.name not in target_names:
                    continue
                for node in ast.walk(fn):
                    if not isinstance(node, ast.Call):
                        continue
                    if (
                        not isinstance(node.func, ast.Name)
                        or node.func.id != "process_mm_info"
                    ):
                        continue
                    kw = {k.arg: k.value for k in node.keywords if k.arg is not None}
                    if _is_true_constant(kw.get("return_video_kwargs")):
                        count += 1
        self.assertEqual(
            count,
            3,
            "two-stage should set return_video_kwargs=True on stage1 and both stage2 decode paths",
        )


if __name__ == "__main__":
    unittest.main()
