"""
Purpose: Verify the lightweight contract of the omnireasoner_infer inference interface.

Main logic:
- Validate that the inference package can be imported in a model-free environment
- Validate interval parsing and normalization behavior
- Validate that the result object retains fields needed by the two-stage judge

Input:
- None

Output:
- pytest/unittest assertion results
"""

from __future__ import annotations

import unittest
from unittest import mock

from omnireasoner_infer import OmniReasonerInfer, TwoStageConfig, TwoStageResult


class TestOmniReasonerInferContract(unittest.TestCase):
    def test_config_uses_shared_two_stage_defaults(self) -> None:
        config = TwoStageConfig(pretrained="dummy")

        self.assertEqual(config.fast_fps, 1)
        self.assertEqual(config.fast_max_frames, 512)
        self.assertEqual(config.fast_max_pixels, 50176)
        self.assertEqual(config.slow_fps, 2)
        self.assertEqual(config.slow_max_frames, 60)
        self.assertEqual(config.slow_max_pixels, 100352)
        self.assertEqual(config.attn_implementation, "flash_attention_2")
        self.assertTrue(config.enable_timeanchor_patch)

    def test_parse_stage1_decision_accepts_lenient_interval(self) -> None:
        decision = OmniReasonerInfer.parse_stage1_decision(
            "<think>need zoom</think><interval> 10 seconds to 14 seconds </interval>",
            duration=100.0,
        )

        self.assertTrue(decision.requested_zoom)
        self.assertEqual(decision.interval, [10.0, 14.0])
        self.assertEqual(decision.format_type, "interval")

    def test_result_exposes_final_output_and_metadata(self) -> None:
        result = TwoStageResult(
            final_output="<think>x</think><answer>B</answer>",
            stage1_output="<think>need zoom</think><interval>[1, 5]</interval>",
            stage2_output="<think>x</think><answer>B</answer>",
            requested_zoom=True,
            interval=[1.0, 5.0],
            stage2_mode="passthrough",
            metadata={"format_valid": True},
        )

        self.assertEqual(result.answer_text, "B")
        self.assertTrue(result.requested_zoom)
        self.assertEqual(result.metadata["format_valid"], True)

    def test_rl_monkey_patch_runs_before_backend_import(self) -> None:
        config = TwoStageConfig(pretrained="dummy")
        with mock.patch.object(OmniReasonerInfer, "_load_backend", return_value=None):
            with mock.patch(
                "omnireasoner_infer.engine.apply_all_patches",
            ) as apply_patches:
                OmniReasonerInfer(config)

        apply_patches.assert_called_once_with()

    def test_generate_group_reuses_stage1_media_once_per_prompt(self) -> None:
        class FakeInfer:
            def __init__(self) -> None:
                self.prepare_calls = 0
                self.generate_calls = 0

            def prepare_stage1_media(self, video_path: str, prompt: str):
                self.prepare_calls += 1
                return {"video_path": video_path, "prompt": prompt}

            def generate_result(
                self,
                video_path: str,
                prompt: str,
                generation_kwargs=None,
                stage1_cache=None,
            ):
                self.generate_calls += 1
                if stage1_cache is None:
                    raise AssertionError("stage1_cache is required")
                return TwoStageResult(
                    final_output=f"<think>x</think><answer>{self.generate_calls}</answer>",
                    stage1_output="stage1",
                    metadata={"cache_prompt": stage1_cache["prompt"]},
                )

        infer = FakeInfer()
        results = OmniReasonerInfer.generate_group(
            infer,
            video_path="/tmp/a.mp4",
            prompt="question",
            num_generations=2,
        )

        self.assertEqual(infer.prepare_calls, 1)
        self.assertEqual(infer.generate_calls, 2)
        self.assertEqual(len(results), 2)

    def test_generate_stage1_only_result_returns_structured_stage1_output(self) -> None:
        config = TwoStageConfig(pretrained="dummy")
        with mock.patch.object(OmniReasonerInfer, "_load_backend", return_value=None):
            with mock.patch(
                "omnireasoner_infer.engine.apply_all_patches",
            ):
                infer = OmniReasonerInfer(config)

        class FakeCache:
            duration = 100.0
            use_audio = False
            stage1_messages = [{"role": "user", "content": "prompt"}]
            audios = None
            images = None
            videos = None
            video_kwargs = {}

        infer.prepare_stage1_media = mock.Mock(return_value=FakeCache())
        infer._model_generate = mock.Mock(
            return_value="<think>direct</think><answer>A</answer>"
        )

        result = infer.generate_stage1_only_result(
            video_path="/tmp/a.mp4",
            prompt="question",
            generation_kwargs={"temperature": 0.7},
        )

        self.assertEqual(result.final_output, "<think>direct</think><answer>A</answer>")
        self.assertEqual(result.stage1_output, "<think>direct</think><answer>A</answer>")
        self.assertIsNone(result.stage2_output)
        self.assertFalse(result.requested_zoom)
        self.assertEqual(result.metadata["duration"], 100.0)
        infer.prepare_stage1_media.assert_called_once_with("/tmp/a.mp4", "question")

    def test_model_generate_uses_torch_inference_mode(self) -> None:
        class FakeContext:
            def __enter__(self):
                return None

            def __exit__(self, exc_type, exc, tb):
                return False

        config = TwoStageConfig(pretrained="dummy")
        with mock.patch.object(OmniReasonerInfer, "_load_backend", return_value=None):
            with mock.patch(
                "omnireasoner_infer.engine.apply_all_patches",
            ):
                infer = OmniReasonerInfer(config)

        infer.processor = mock.Mock()
        infer.processor.apply_chat_template.return_value = "prompt"

        class FakeInputs(dict):
            def __init__(self):
                super().__init__({"input_ids": [[1]]})
                self.input_ids = [[1]]

            def to(self, *_args, **_kwargs):
                return self

        infer.processor.return_value = FakeInputs()
        infer.processor.batch_decode.return_value = ["decoded"]
        infer.tokenizer = mock.Mock(eos_token_id=1, pad_token_id=0)
        infer.model = mock.Mock(dtype=mock.Mock(), device="cpu")
        infer.model.generate.return_value = [[1, 2, 3]]
        infer._is_thinker_only = True

        with mock.patch(
            "omnireasoner_infer.engine.torch.inference_mode",
            return_value=FakeContext(),
        ) as inference_mode:
            infer._model_generate([], None, None, None, {}, False)

        inference_mode.assert_called_once()


if __name__ == "__main__":
    unittest.main()
