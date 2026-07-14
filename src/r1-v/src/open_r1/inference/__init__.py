"""
Purpose: Export OmniReasoner inference interface via the open_r1.inference path.

Main logic:
- Re-export two-stage inference classes from omnireasoner_infer
- Keep the old open_r1.__init__ reserved import usable

Input:
- Python import

Output:
- TwoStageConfig / TwoStageResult / TwoStageInferencer
"""

from omnireasoner_infer import OmniReasonerInfer, TwoStageConfig, TwoStageResult

TwoStageInferencer = OmniReasonerInfer

__all__ = ["OmniReasonerInfer", "TwoStageConfig", "TwoStageResult", "TwoStageInferencer"]
