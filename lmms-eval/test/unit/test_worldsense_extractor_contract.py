"""
用途: 约束 WorldSense 对 two-stage tagged answers 的抽取口径。

主要逻辑:
- 校验带 `<think>...<answer>` 的输出优先使用最后一个 `<answer>` 标签
- 校验没有结构化标签时仍回退到旧的 plain-text 解析

输入:
- 模拟的 WorldSense 多选输出文本

输出:
- unittest 断言结果
"""

from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
TARGET_FILE = REPO_ROOT / "lmms-eval/lmms_eval/tasks/worldsense/utils.py"


def _load_module():
    loguru_stub = types.ModuleType("loguru")
    loguru_stub.logger = types.SimpleNamespace(info=lambda *args, **kwargs: None)
    sys.modules.setdefault("loguru", loguru_stub)
    spec = importlib.util.spec_from_file_location("worldsense_utils_test_module", TARGET_FILE)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class TestWorldsenseExtractorContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.utils = _load_module()

    def test_extract_final_answer_tag_prefers_last_tag(self) -> None:
        text = (
            "<think>I compare A and C first.</think><interval>[1, 2]</interval>\n"
            "<|stage_sep|>\n"
            "<think>After zoom I choose D, not A.</think><answer>D</answer>"
        )
        answer = self.utils.extract_final_answer_tag(text, ["A", "B", "C", "D"])
        self.assertEqual(answer, "D")

    def test_worldsense_process_results_prefers_tagged_answer_over_think_mentions(self) -> None:
        doc = {
            "candidates": ["A. alpha", "B. beta", "C. gamma", "D. delta"],
            "answer": "D",
            "index": 7,
            "task_type": "Spatial Relation",
            "task_domain": "Understanding",
            "duration": "<1min",
            "audio_class": ["Music"],
        }
        pred = (
            "<think>I first considered A and then C. "
            "The final evidence supports D.</think><answer>D</answer>"
        )
        result = self.utils.worldsense_process_results(doc, [pred])["worldsense_score"]
        self.assertEqual(result["score"], 1.0)

    def test_worldsense_process_results_falls_back_to_plain_text_parser(self) -> None:
        doc = {
            "candidates": ["A. alpha", "B. beta", "C. gamma"],
            "answer": "B",
            "index": 9,
            "task_type": "Audio Change",
            "task_domain": "Reasoning",
            "duration": "1-2min",
            "audio_class": ["Speech"],
        }
        pred = "The correct option is B."
        result = self.utils.worldsense_process_results(doc, [pred])["worldsense_score"]
        self.assertEqual(result["score"], 1.0)


if __name__ == "__main__":
    unittest.main()
