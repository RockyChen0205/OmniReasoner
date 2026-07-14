"""
用途: 校验 FSDP2 SFT trainer 的 train/loss 日志口径在梯度累积下为窗口平均值。

主要逻辑:
- 直接调用 fsdp2 trainer 的 loss logging 累加器
- 验证 accumulation 窗口内返回平均 loss

输入:
- 无

输出:
- unittest 断言结果
"""

import unittest
from pathlib import Path
import importlib.util


REPO_ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = REPO_ROOT / "src" / "lmms_engine" / "train" / "fsdp2" / "loss_logging.py"
SPEC = importlib.util.spec_from_file_location("fsdp2_loss_logging", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
SPEC.loader.exec_module(MODULE)
LossWindowAccumulator = MODULE.LossWindowAccumulator


class TestFSDP2TrainerLossLogging(unittest.TestCase):
    def test_loss_logging_accumulates_micro_batches_and_resets(self):
        accumulator = LossWindowAccumulator()

        accumulator.add(2.0)
        accumulator.add(4.0)
        accumulator.add(6.0)
        accumulator.add(8.0)

        self.assertEqual(accumulator.mean(), 5.0)
        self.assertEqual(accumulator.consume(), 5.0)
        self.assertEqual(accumulator._loss_sum, 0.0)
        self.assertEqual(accumulator._loss_count, 0)

    def test_loss_logging_handles_single_step_window(self):
        accumulator = LossWindowAccumulator()

        accumulator.add(3.5)

        self.assertEqual(accumulator.consume(), 3.5)
        self.assertEqual(accumulator._loss_sum, 0.0)
        self.assertEqual(accumulator._loss_count, 0)


if __name__ == "__main__":
    unittest.main()
