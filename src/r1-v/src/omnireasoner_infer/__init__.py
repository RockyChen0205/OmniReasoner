"""
用途: 暴露 OmniReasoner 两阶段推理引擎的公共接口。

主要逻辑:
- 导出推理配置、结果对象和推理器
- 保持顶层导入轻量，避免无模型测试环境加载重依赖

输入:
- Python import

输出:
- TwoStageConfig / TwoStageResult / OmniReasonerInfer
"""

from .engine import OmniReasonerInfer, Stage1Decision, TwoStageConfig, TwoStageResult

__all__ = [
    "OmniReasonerInfer",
    "Stage1Decision",
    "TwoStageConfig",
    "TwoStageResult",
]
