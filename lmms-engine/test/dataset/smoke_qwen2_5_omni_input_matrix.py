#!/usr/bin/env python3
"""
用途: 以轻量 stub 方式验证 Qwen2.5-Omni 四类样本的输入参数契约

主要逻辑:
- 复用 coldstart_sft_dataset 的 load_from_json 路径构造模型输入
- 覆盖纯文本/纯视频/视频+音频/多轮四类样本
- 将输入组装为 forward payload 并用假模型签名做参数匹配校验

输入:
- --output_json: 可选，写出 smoke 矩阵结果 JSON

输出:
- [stdout]: 四类样本 smoke 结果
- [*.json]: 可选 smoke 矩阵详情
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Qwen2.5-Omni input smoke matrix")
    parser.add_argument(
        "--output_json",
        default="",
        help="Optional output json path",
    )
    return parser.parse_args()


def install_minimal_stubs(repo_root: Path) -> None:
    class DummyLogger:
        def __getattr__(self, _name: str):
            return lambda *args, **kwargs: None

    sys.modules.setdefault("loguru", SimpleNamespace(logger=DummyLogger()))

    if "datasets" not in sys.modules:
        datasets_module = types.ModuleType("datasets")

        class DummyDataset(list):
            @classmethod
            def from_list(cls, values):
                return cls(values)

        datasets_module.Dataset = DummyDataset
        sys.modules["datasets"] = datasets_module

    src_root = repo_root / "src" / "lmms_engine"
    lmms_engine_pkg = sys.modules.setdefault(
        "lmms_engine", types.ModuleType("lmms_engine")
    )
    lmms_engine_pkg.__path__ = [str(src_root)]

    datasets_pkg = sys.modules.setdefault(
        "lmms_engine.datasets", types.ModuleType("lmms_engine.datasets")
    )
    datasets_pkg.__path__ = [str(src_root / "datasets")]

    iterable_pkg = sys.modules.setdefault(
        "lmms_engine.datasets.iterable",
        types.ModuleType("lmms_engine.datasets.iterable"),
    )
    iterable_pkg.__path__ = [str(src_root / "datasets" / "iterable")]

    collator_module = types.ModuleType("lmms_engine.datasets.collator")

    class VisionCollator:
        def __init__(self, _processor):
            pass

    collator_module.VisionCollator = VisionCollator
    sys.modules["lmms_engine.datasets.collator"] = collator_module

    mm_iterable_module = types.ModuleType(
        "lmms_engine.datasets.iterable.multimodal_iterable_dataset"
    )

    class MultiModalIterableDataset:
        def _build_from_config(self):
            return None

    mm_iterable_module.MultiModalIterableDataset = MultiModalIterableDataset
    sys.modules["lmms_engine.datasets.iterable.multimodal_iterable_dataset"] = (
        mm_iterable_module
    )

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


def load_coldstart_dataset_class(repo_root: Path):
    install_minimal_stubs(repo_root)

    constants_path = (
        repo_root
        / "src"
        / "lmms_engine"
        / "datasets"
        / "iterable"
        / "coldstart_two_stage_constants.py"
    )
    dataset_path = (
        repo_root
        / "src"
        / "lmms_engine"
        / "datasets"
        / "iterable"
        / "coldstart_sft_dataset.py"
    )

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

    return (
        dataset_module.ColdStartSFTDataset,
        constants_module.resolve_two_stage_video_profile,
    )


class DummyProcessor:
    sampling_rate = 16000
    audio_max_length = 30

    def process(self, images, hf_messages, audios, videos, sampling_rate, **kwargs):
        seq_len = 24
        outputs: dict[str, Any] = {
            "input_ids": torch.arange(1, seq_len + 1, dtype=torch.long),
            "labels": torch.arange(1, seq_len + 1, dtype=torch.long),
        }

        if videos is not None and len(videos) > 0:
            video_count = len(videos)
            outputs["pixel_values_videos"] = torch.zeros(
                (video_count, 3, 2, 2), dtype=torch.float32
            )
            outputs["video_grid_thw"] = torch.tensor(
                [[2, 2, 2]] * video_count, dtype=torch.long
            )
            fps_list = kwargs.get("fps", [1.0] * video_count)
            outputs["video_second_per_grid"] = torch.tensor(
                [2.0 / float(fps) for fps in fps_list], dtype=torch.float32
            )

        if audios is not None and len(audios) > 0:
            audio_count = len(audios)
            outputs["input_features"] = torch.zeros(
                (audio_count, 80, 16), dtype=torch.float32
            )
            outputs["feature_attention_mask"] = torch.ones(
                (audio_count, 80), dtype=torch.long
            )
            outputs["audio_feature_lengths"] = torch.full(
                (audio_count,), 40, dtype=torch.long
            )

        if "use_audio_in_video" in kwargs:
            outputs["use_audio_in_video"] = bool(kwargs["use_audio_in_video"])

        return outputs


def build_dataset(coldstart_cls, resolve_profile, use_audio_in_video: bool):
    dataset = coldstart_cls.__new__(coldstart_cls)
    dataset.config = SimpleNamespace(
        extra_kwargs={
            "force_two_stage_video_params": True,
            "fast_fps": 1,
            "fast_max_frames": 512,
            "fast_max_pixels": 50176,
            "slow_fps": 4,
            "slow_max_frames": 60,
            "slow_max_pixels": 100352,
            "enable_time_anchors": True,
            "use_audio_in_video": use_audio_in_video,
        },
        fps=1,
        video_max_pixels=25088,
        video_min_pixels=3136,
        video_max_frames=768,
    )
    dataset.processor = DummyProcessor()
    dataset._two_stage_profile = resolve_profile(dataset.config.extra_kwargs)

    def fake_loader(
        video_path: str,
        data_folder: str | None,
        video_start: float | None = None,
        video_end: float | None = None,
        fps: float | None = None,
        max_pixels: int | None = None,
        min_pixels: int | None = None,
        max_frames: int | None = None,
    ):
        del video_path, data_folder, max_pixels, min_pixels, max_frames
        frame_count = 8 if video_start is None and video_end is None else 12
        frames = np.zeros((frame_count, 3, 16, 16), dtype=np.uint8)
        sampled_fps = float(fps or 1.0)
        extracted_audio = None
        if use_audio_in_video:
            extracted_audio = np.zeros(
                (dataset.processor.sampling_rate * 3,), dtype=np.float32
            )
        return frames, sampled_fps, extracted_audio

    dataset._load_video_with_params = fake_loader
    return dataset


def build_case_sample(case_name: str) -> dict[str, Any]:
    if case_name == "text_only":
        return {
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": "sys"}]},
                {"role": "user", "content": [{"type": "text", "text": "hello"}]},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "<think>x</think><answer>y</answer>"}
                    ],
                },
            ]
        }

    if case_name == "video_only":
        return {
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": "sys"}]},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "video_url",
                            "video_url": {"url": "file:///tmp/v1.mp4"},
                        },
                        {"type": "text", "text": "look"},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "<think>x</think><answer>y</answer>"}
                    ],
                },
            ]
        }

    if case_name == "video_audio":
        return {
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": "sys"}]},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "video_url",
                            "video_url": {"url": "file:///tmp/v2.mp4"},
                        },
                        {"type": "text", "text": "listen and watch"},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "<think>x</think><answer>y</answer>"}
                    ],
                },
            ]
        }

    if case_name == "multiturn":
        return {
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": "sys"}]},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "video_url",
                            "video_url": {"url": "file:///tmp/v3.mp4"},
                        },
                        {"type": "text", "text": "stage1"},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "text",
                            "text": "<think>x</think><interval>[1,2]</interval>",
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "zoom"},
                        {
                            "type": "video_url",
                            "video_url": {"url": "file:///tmp/v3.mp4"},
                            "video_start": 1.0,
                            "video_end": 6.0,
                        },
                    ],
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "<think>x</think><answer>y</answer>"}
                    ],
                },
            ]
        }

    raise ValueError(f"unknown case: {case_name}")


def build_forward_payload(inputs: dict[str, Any]) -> dict[str, Any]:
    payload = dict(inputs)
    input_ids = payload["input_ids"]
    if input_ids.dim() == 1:
        payload["input_ids"] = input_ids.unsqueeze(0)
    labels = payload["labels"]
    if labels.dim() == 1:
        payload["labels"] = labels.unsqueeze(0)
    payload["attention_mask"] = payload["input_ids"].ne(0).long()
    return payload


def fake_forward(
    input_ids,
    attention_mask=None,
    labels=None,
    pixel_values=None,
    pixel_values_videos=None,
    image_grid_thw=None,
    video_grid_thw=None,
    input_features=None,
    feature_attention_mask=None,
    audio_feature_lengths=None,
    video_second_per_grid=None,
    use_audio_in_video=None,
):
    del (
        input_ids,
        attention_mask,
        labels,
        pixel_values,
        pixel_values_videos,
        image_grid_thw,
        video_grid_thw,
        input_features,
        feature_attention_mask,
        audio_feature_lengths,
        video_second_per_grid,
        use_audio_in_video,
    )
    return True


def run_case(repo_root: Path, case_name: str) -> dict[str, Any]:
    coldstart_cls, resolve_profile = load_coldstart_dataset_class(repo_root)
    use_audio = case_name in {"video_audio", "multiturn"}
    dataset = build_dataset(
        coldstart_cls, resolve_profile, use_audio_in_video=use_audio
    )
    sample = build_case_sample(case_name)
    inputs = dataset.load_from_json(sample, data_folder=None)
    payload = build_forward_payload(inputs)

    status = "pass"
    error = ""
    try:
        fake_forward(**payload)
    except TypeError as exc:
        status = "fail"
        error = str(exc)

    return {
        "case": case_name,
        "status": status,
        "input_keys": sorted(list(inputs.keys())),
        "forward_keys": sorted(list(payload.keys())),
        "error": error,
    }


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[2]

    cases = ["text_only", "video_only", "video_audio", "multiturn"]
    results = [run_case(repo_root, case_name) for case_name in cases]

    has_fail = any(item["status"] != "pass" for item in results)
    for item in results:
        print(f"case={item['case']} status={item['status']}")
        print(f"  input_keys={item['input_keys']}")
        print(f"  forward_keys={item['forward_keys']}")
        if item["error"]:
            print(f"  error={item['error']}")

    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "qwen2_5_omni.smoke_matrix.v1",
            "results": results,
            "status": "fail" if has_fail else "pass",
        }
        with output_path.open("w", encoding="utf-8") as file_obj:
            json.dump(payload, file_obj, ensure_ascii=False, indent=2)
            file_obj.write("\n")
        print(f"output_json={output_path}")

    if has_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
