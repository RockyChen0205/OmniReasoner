"""
用途: 为 FSDP2 训练提供兼容梯度累积的 loss 日志聚合器。

主要逻辑:
- 按 micro-batch 累加已规约的 loss 标量
- 在一个 accumulation window 结束时输出窗口平均值并重置状态

输入:
- reduced_loss_item: 当前 micro-batch 的已规约 loss 标量

输出:
- 当前窗口平均 loss，或消费后重置的窗口平均 loss
"""


class LossWindowAccumulator:
    def __init__(self) -> None:
        self._loss_sum = 0.0
        self._loss_count = 0

    def add(self, reduced_loss_item: float) -> None:
        self._loss_sum += float(reduced_loss_item)
        self._loss_count += 1

    def mean(self) -> float:
        if self._loss_count <= 0:
            return 0.0
        return self._loss_sum / self._loss_count

    def consume(self) -> float:
        logged_loss = self.mean()
        self._loss_sum = 0.0
        self._loss_count = 0
        return logged_loss
