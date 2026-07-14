"""
用途: 验证 Qwen2.5-Omni 训练路径与 raw processor 语义对齐

主要逻辑:
- 验证 coldstart_sft 不为视频内音频注入 fake audio placeholder
- 验证视频内音频按每个 video 保持单条 audio item，不做 chunk 累加
- 验证 Qwen2_5OmniDataProcessor.process 直接调用底层 raw processor

输入:
- 最小化 stub dataset / processor / tokenizer

输出:
- unittest 断言结果
"""

from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _install_dataset_stubs() -> None:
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

    src_root = _repo_root() / "src" / "lmms_engine"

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
    mapping_module.register_processor = register_dataset
    sys.modules["lmms_engine.mapping_func"] = mapping_module

    train_utils_module = types.ModuleType("lmms_engine.utils.train_utils")

    class TrainUtilities:
        @staticmethod
        def convert_open_to_hf(messages):
            return messages

    train_utils_module.TrainUtilities = TrainUtilities
    sys.modules["lmms_engine.utils.train_utils"] = train_utils_module


def _load_coldstart_dataset_class():
    _install_dataset_stubs()
    repo_root = _repo_root()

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


class _DatasetDummyProcessor:
    sampling_rate = 16000
    audio_max_length = 30

    def process(self, images, hf_messages, audios, videos, sampling_rate, **kwargs):
        return {
            "images": images,
            "hf_messages": hf_messages,
            "audios": audios,
            "videos": videos,
            "kwargs": kwargs,
            "sampling_rate": sampling_rate,
        }


class TestColdStartRawAlignment(unittest.TestCase):
    def test_video_extracted_audio_stays_single_item_without_fake_placeholder(self):
        coldstart_cls, resolve_profile = _load_coldstart_dataset_class()

        dataset = coldstart_cls.__new__(coldstart_cls)
        dataset.config = SimpleNamespace(
            extra_kwargs={
                "force_two_stage_video_params": True,
                "fast_fps": 1,
                "fast_max_frames": 512,
                "fast_max_pixels": 50176,
                "use_audio_in_video": True,
                "enable_time_anchors": True,
            },
            fps=1,
            video_max_pixels=25088,
            video_min_pixels=3136,
            video_max_frames=768,
        )
        dataset.processor = _DatasetDummyProcessor()
        dataset._two_stage_profile = resolve_profile(dataset.config.extra_kwargs)

        def fake_loader(**_kwargs):
            frames = np.zeros((8, 3, 16, 16), dtype=np.uint8)
            extracted_audio = np.zeros((90 * dataset.processor.sampling_rate,), dtype=np.float32)
            return frames, 1.0, extracted_audio

        dataset._load_video_with_params = fake_loader

        sample = {
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": "sys"}]},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "video_url",
                            "video_url": {"url": "file:///tmp/v1.mp4"},
                        },
                        {"type": "text", "text": "describe the video"},
                    ],
                },
                {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
            ]
        }

        outputs = dataset.load_from_json(sample, data_folder=None)

        content_types = [item["type"] for item in outputs["hf_messages"][1]["content"]]
        self.assertEqual(
            content_types,
            ["video_url", "text"],
            "video-extracted audio should stay implicit in raw processor mode",
        )
        self.assertEqual(
            len(outputs["audios"]),
            1,
            "raw processor alignment expects one extracted audio item per video",
        )
        self.assertTrue(outputs["kwargs"]["use_audio_in_video"])


def _install_processor_stubs() -> None:
    _install_dataset_stubs()

    transformers_module = types.ModuleType("transformers")

    class _DummyKwargs(dict):
        pass

    class _DummyHFProcessor:
        @classmethod
        def from_pretrained(cls, *_args, **_kwargs):
            raise AssertionError("from_pretrained should not be called in unit test")

    transformers_module.Qwen2_5OmniProcessor = _DummyHFProcessor
    sys.modules["transformers"] = transformers_module

    processing_module = types.ModuleType("transformers.models.qwen2_5_omni.processing_qwen2_5_omni")
    processing_module.Qwen2_5OmniProcessorKwargs = _DummyKwargs
    sys.modules["transformers.models.qwen2_5_omni.processing_qwen2_5_omni"] = processing_module

    base_module = types.ModuleType("lmms_engine.datasets.processor.base_qwen2_5_processor")

    class BaseQwen2_5_DataProcessor:
        pass

    base_module.BaseQwen2_5_DataProcessor = BaseQwen2_5_DataProcessor
    sys.modules["lmms_engine.datasets.processor.base_qwen2_5_processor"] = base_module


def _load_qwen_omni_processor_class():
    _install_processor_stubs()
    repo_root = _repo_root()
    processor_path = repo_root / "src" / "lmms_engine" / "datasets" / "processor" / "qwen2_5_omni_processor.py"
    module_name = "lmms_engine.datasets.processor.qwen2_5_omni_processor_test"

    processor_spec = importlib.util.spec_from_file_location(module_name, processor_path)
    processor_module = importlib.util.module_from_spec(processor_spec)
    processor_module.__package__ = "lmms_engine.datasets.processor"
    sys.modules[module_name] = processor_module
    processor_spec.loader.exec_module(processor_module)
    return processor_module.Qwen2_5OmniDataProcessor


class _FakeTokenizer:
    pad_token_id = 0
    init_kwargs = {}
    additional_special_tokens = []

    def encode(self, text, **_kwargs):
        return [ord(ch) for ch in text]

    def __call__(self, text, **_kwargs):
        if isinstance(text, list):
            return {"input_ids": [self.encode(item) for item in text]}
        return {"input_ids": [self.encode(text)]}

    def convert_tokens_to_ids(self, token):
        return sum(ord(ch) for ch in token)


class _FakeRawProcessor:
    def __init__(self):
        self.called = False
        self.tokenizer = _FakeTokenizer()
        self.feature_extractor = SimpleNamespace(sampling_rate=16000)

    def _merge_kwargs(self, *_args, **kwargs):
        return {
            "text_kwargs": {},
            "images_kwargs": {},
            "videos_kwargs": kwargs,
            "audio_kwargs": {},
        }

    def apply_chat_template(self, conversations, tokenize=False, **_kwargs):
        pieces = []
        for message in conversations:
            text_parts = [content.get("text", "") for content in message["content"] if "text" in content]
            pieces.append(f"<|im_start|>{message['role']}\n{''.join(text_parts)}<|im_end|>\n")
        rendered = "".join(pieces)
        if tokenize:
            return [self.tokenizer.encode(rendered)]
        return rendered

    def replace_multimodal_special_tokens(
        self,
        text,
        *_args,
        **_kwargs,
    ):
        return text

    def __call__(self, text=None, images=None, videos=None, audio=None, return_tensors=None, **kwargs):
        del images, videos, audio, return_tensors, kwargs
        self.called = True
        encoded = torch.tensor([self.tokenizer.encode(text)], dtype=torch.long)
        return {
            "input_ids": encoded,
            "attention_mask": torch.ones_like(encoded),
        }


class TestQwenOmniProcessorRawPath(unittest.TestCase):
    def test_process_calls_raw_processor_directly(self):
        processor_cls = _load_qwen_omni_processor_class()
        instance = processor_cls.__new__(processor_cls)
        instance.processor = _FakeRawProcessor()
        instance.config = SimpleNamespace(extra_kwargs={})

        hf_messages = [
            {"role": "user", "content": [{"type": "text", "text": "hello"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "world"}]},
        ]

        outputs = instance.process(
            images=None,
            hf_messages=hf_messages,
            audios=None,
            sampling_rate=16000,
            videos=None,
        )

        self.assertTrue(instance.processor.called, "raw Qwen2.5-Omni processor should be invoked directly")
        self.assertIn("labels", outputs)
        self.assertEqual(outputs["input_ids"].shape, outputs["labels"].shape)


if __name__ == "__main__":
    unittest.main()
