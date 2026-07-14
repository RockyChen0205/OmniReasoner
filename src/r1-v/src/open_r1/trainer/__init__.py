"""
`trainer` package.

Note: Some utility modules (e.g. `format_utils.py`) are useful for inference/eval tooling.
Importing them should not hard-require heavyweight training dependencies.
"""

try:  # pragma: no cover
    from .grpo_trainer import GRPOTrainer

    __all__ = ["GRPOTrainer"]
except Exception:
    # Allow importing lightweight utilities like `trainer.format_utils` without installing
    # the full training stack in the runtime environment.
    GRPOTrainer = None  # type: ignore
    __all__ = []
