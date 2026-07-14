"""
用途: 验证 cold-start SFT 数据集时序参数对齐逻辑

主要逻辑:
- 验证 5 轮样本下 `fps` 与 `video_durations` 与视频顺序一致
- 验证 two-stage fast/slow 参数在强制模式下稳定生效
- 验证显式 `duration` 字段优先级高于推导时长

输入:
- 构造的最小 messages 样本（3轮/5轮）

输出:
- 单元测试断言（kwargs 对齐与参数生效）
"""

from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def _install_minimal_stubs():
    class _DummyLogger:
        def __getattr__(self, _name):
            return lambda *args, **kwargs: None

    sys.modules.setdefault("loguru", SimpleNamespace(logger=_DummyLogger()))

    if "datasets" not in sys.modules:
        datasets_module = types.ModuleType("datasets")

        class _DummyDataset(list):
            @classmethod
            def from_list(cls, values):
                return cls(values)

        datasets_module.Dataset = _DummyDataset
        sys.modules["datasets"] = datasets_module

    repo_root = Path(__file__).resolve().parents[2]
    src_root = repo_root / "src" / "lmms_engine"

    lmms_engine_pkg = sys.modules.setdefault("lmms_engine", types.ModuleType("lmms_engine"))
    lmms_engine_pkg.__path__ = [str(src_root)]

    datasets_pkg = sys.modules.setdefault("lmms_engine.datasets", types.ModuleType("lmms_engine.datasets"))
    datasets_pkg.__path__ = [str(src_root / "datasets")]

    iterable_pkg = sys.modules.setdefault(
        "lmms_engine.datasets.iterable", types.ModuleType("lmms_engine.datasets.iterable")
    )
    iterable_pkg.__path__ = [str(src_root / "datasets" / "iterable")]

    collator_module = types.ModuleType("lmms_engine.datasets.collator")

    class VisionCollator:
        def __init__(self, _processor):
            pass

    collator_module.VisionCollator = VisionCollator
    sys.modules["lmms_engine.datasets.collator"] = collator_module

    mm_iterable_module = types.ModuleType("lmms_engine.datasets.iterable.multimodal_iterable_dataset")

    class MultiModalIterableDataset:
        def _build_from_config(self):
            return None

    mm_iterable_module.MultiModalIterableDataset = MultiModalIterableDataset
    sys.modules["lmms_engine.datasets.iterable.multimodal_iterable_dataset"] = mm_iterable_module

    mapping_module = types.ModuleType("lmms_engine.mapping_func")

    def register_dataset(_name):
        def deco(cls):
            return cls

        return deco

    mapping_module.register_dataset = register_dataset
    sys.modules["lmms_engine.mapping_func"] = mapping_module

    train_utils_module = types.ModuleType("lmms_engine.utils.train_utils")

    class TrainUtilities:
        @staticmethod
        def convert_open_to_hf(messages):
            return messages

    train_utils_module.TrainUtilities = TrainUtilities
    sys.modules["lmms_engine.utils.train_utils"] = train_utils_module


def _load_target_modules():
    _install_minimal_stubs()

    repo_root = Path(__file__).resolve().parents[2]
    constants_path = repo_root / "src" / "lmms_engine" / "datasets" / "iterable" / "coldstart_two_stage_constants.py"
    dataset_path = repo_root / "src" / "lmms_engine" / "datasets" / "iterable" / "coldstart_sft_dataset.py"

    constants_spec = importlib.util.spec_from_file_location(
        "lmms_engine.datasets.iterable.coldstart_two_stage_constants", constants_path
    )
    constants_module = importlib.util.module_from_spec(constants_spec)
    sys.modules[constants_spec.name] = constants_module
    constants_spec.loader.exec_module(constants_module)

    dataset_spec = importlib.util.spec_from_file_location(
        "lmms_engine.datasets.iterable.coldstart_sft_dataset", dataset_path
    )
    dataset_module = importlib.util.module_from_spec(dataset_spec)
    sys.modules[dataset_spec.name] = dataset_module
    dataset_spec.loader.exec_module(dataset_module)

    return dataset_module.ColdStartSFTDataset, constants_module.resolve_two_stage_video_profile


ColdStartSFTDataset, resolve_two_stage_video_profile = _load_target_modules()


class _DummyProcessor:
    sampling_rate = 16000
    audio_max_length = 30

    def process(
        self,
        images,
        hf_messages,
        audios,
        videos,
        sampling_rate,
        **kwargs,
    ):
        return {
            "images": images,
            "hf_messages": hf_messages,
            "audios": audios,
            "videos": videos,
            "kwargs": kwargs,
            "sampling_rate": sampling_rate,
        }


def _build_dataset(extra_kwargs=None):
    ds = ColdStartSFTDataset.__new__(ColdStartSFTDataset)
    ds.config = SimpleNamespace(
        extra_kwargs=extra_kwargs or {},
        fps=1,
        video_max_pixels=999999,
        video_min_pixels=3136,
        video_max_frames=768,
    )
    ds.processor = _DummyProcessor()
    ds._two_stage_profile = resolve_two_stage_video_profile(ds.config.extra_kwargs)
    return ds


class TestColdStartSFTAlignment(unittest.TestCase):
    def test_five_turn_alignment_and_two_stage_enforcement(self):
        ds = _build_dataset(
            {
                "force_two_stage_video_params": True,
                "fast_fps": 1,
                "fast_max_frames": 512,
                "fast_max_pixels": 50176,
                "slow_fps": 4,
                "slow_max_frames": 60,
                "slow_max_pixels": 100352,
                "enable_time_anchors": True,
                "use_audio_in_video": False,
            }
        )

        calls = []

        def fake_loader(
            video_path,
            data_folder,
            video_start=None,
            video_end=None,
            fps=None,
            max_pixels=None,
            min_pixels=None,
            max_frames=None,
        ):
            calls.append(
                {
                    "video_path": video_path,
                    "video_start": video_start,
                    "video_end": video_end,
                    "fps": fps,
                    "max_pixels": max_pixels,
                    "min_pixels": min_pixels,
                    "max_frames": max_frames,
                }
            )
            if video_start is None and video_end is None:
                frames = np.zeros((10, 3, 16, 16), dtype=np.uint8)
            else:
                frames = np.zeros((20, 3, 16, 16), dtype=np.uint8)
            return frames, float(fps), None

        ds._load_video_with_params = fake_loader

        sample = {
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": "sys"}]},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "video_url",
                            "video_url": {"url": "file:///tmp/v1.mp4"},
                            "fps": 99.0,
                            "max_frames": 1,
                            "max_pixels": 1,
                            "min_pixels": 1,
                        },
                        {"type": "text", "text": "stage1"},
                    ],
                },
                {"role": "assistant", "content": [{"type": "text", "text": "a1"}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Zoom-in video clip [30.0, 80.0] seconds:"},
                        {
                            "type": "video_url",
                            "video_url": {"url": "file:///tmp/v1.mp4"},
                            "video_start": 30.0,
                            "video_end": 80.0,
                            "fps": 123.0,
                            "max_frames": 2,
                            "max_pixels": 2,
                            "min_pixels": 2,
                        },
                    ],
                },
                {"role": "assistant", "content": [{"type": "text", "text": "a2"}]},
            ]
        }

        outputs = ds.load_from_json(sample, data_folder=None)
        kwargs = outputs["kwargs"]

        self.assertEqual(len(outputs["videos"]), 2)
        self.assertEqual(kwargs["fps"], [1.0, 4.0])
        self.assertEqual(kwargs["video_durations"], [10.0, 50.0])
        self.assertEqual(len(kwargs["fps"]), len(kwargs["video_durations"]))

        self.assertEqual(calls[0]["fps"], 1)
        self.assertEqual(calls[0]["max_frames"], 512)
        self.assertEqual(calls[0]["max_pixels"], 50176)
        self.assertEqual(calls[1]["fps"], 4)
        self.assertEqual(calls[1]["max_frames"], 60)
        self.assertEqual(calls[1]["max_pixels"], 100352)

    def test_duration_field_has_priority(self):
        ds = _build_dataset(
            {
                "force_two_stage_video_params": True,
                "fast_fps": 1,
                "fast_max_frames": 512,
                "fast_max_pixels": 50176,
                "enable_time_anchors": True,
                "use_audio_in_video": False,
            }
        )

        def fake_loader(**kwargs):
            frames = np.zeros((30, 3, 16, 16), dtype=np.uint8)
            return frames, 1.0, None

        ds._load_video_with_params = fake_loader

        sample = {
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": "sys"}]},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "video_url",
                            "video_url": {"url": "file:///tmp/v2.mp4"},
                            "duration": 12.5,
                            "fps": 200.0,
                        },
                        {"type": "text", "text": "stage1"},
                    ],
                },
                {"role": "assistant", "content": [{"type": "text", "text": "a1"}]},
            ]
        }

        outputs = ds.load_from_json(sample, data_folder=None)
        kwargs = outputs["kwargs"]
        self.assertEqual(kwargs["fps"], [1.0])
        self.assertEqual(kwargs["video_durations"], [12.5])


if __name__ == "__main__":
    unittest.main()
