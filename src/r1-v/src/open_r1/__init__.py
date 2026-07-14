"""open_r1 package entrypoint (optional).

This repo is often run by adding `open_r1/` directly to PYTHONPATH, in which case
subpackages like `trainer/` and `inference/` are imported as top-level modules.

When installed as a package (parent dir on PYTHONPATH), `open_r1.*` imports are available.
"""

try:  # pragma: no cover
    from .inference import TwoStageConfig, TwoStageInferencer, TwoStageResult

    __all__ = ["TwoStageConfig", "TwoStageInferencer", "TwoStageResult"]
except Exception:
    __all__ = []

