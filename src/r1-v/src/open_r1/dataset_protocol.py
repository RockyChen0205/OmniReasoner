"""
Purpose: Provide the unified dataset protocol layer (type normalization, sample validation, trainer-compatible field flattening).

Main logic:
- Normalize problem_type aliases into three canonical problem types
- Unify labels structure and fill in default empty values
- Perform strict v1 schema validation via validate_or_raise
- Flatten labels.anomaly into trainer-compatible keys (anomaly_type/start/end)

Input:
- record: Raw sample dictionary

Output:
- normalized record: Sample dictionary satisfying v1 schema and compatible with trainer
"""

from __future__ import annotations

import copy
from typing import Any

try:
    from dataset_schema import SCHEMA_VERSION_V1, validate_unified_record
except Exception:  # pragma: no cover
    from open_r1.dataset_schema import SCHEMA_VERSION_V1, validate_unified_record


PROBLEM_TYPE_ALIASES = {
    "multiple_choice": "multiple_choice",
    "multiple choice": "multiple_choice",
    "mcq": "multiple_choice",
    "anomaly_detection": "anomaly_detection",
    "anomaly detection": "anomaly_detection",
    "anomaly": "anomaly_detection",
    "open_ended": "open_ended",
    "open-ended": "open_ended",
    "open ended": "open_ended",
    "free-form": "open_ended",
    "free form": "open_ended",
    "numerical": "open_ended",
    "ocr": "open_ended",
    "regression": "open_ended",
    "tal": "open_ended",
    "tvg": "open_ended",
    "temporal_reasoning": "open_ended",
    "temporal reasoning": "open_ended",
}


def normalize_problem_type(problem_type: Any) -> str:
    key = str(problem_type or "").strip().lower().replace("_", " ")
    if key in PROBLEM_TYPE_ALIASES:
        return PROBLEM_TYPE_ALIASES[key]
    if "anomaly" in key:
        return "anomaly_detection"
    if "choice" in key or "mcq" in key:
        return "multiple_choice"
    return "open_ended"


def _normalize_interval_list(value: Any) -> list[list[float]] | None:
    if value is None:
        return None
    if not isinstance(value, list):
        return None
    output: list[list[float]] = []
    for interval in value:
        if not isinstance(interval, (list, tuple)) or len(interval) != 2:
            continue
        start, end = interval
        if isinstance(start, (int, float)) and isinstance(end, (int, float)):
            output.append([float(start), float(end)])
    return output


def _normalize_labels(labels: Any) -> dict[str, Any]:
    labels = labels if isinstance(labels, dict) else {}
    anomaly = labels.get("anomaly", None)
    normalized_anomaly = None
    if isinstance(anomaly, dict):
        anomaly_type = anomaly.get("type")
        start = anomaly.get("start")
        end = anomaly.get("end")
        if (
            isinstance(anomaly_type, str)
            and isinstance(start, (int, float))
            and isinstance(end, (int, float))
        ):
            normalized_anomaly = {
                "type": anomaly_type,
                "start": float(start),
                "end": float(end),
            }

    return {
        "correct_answer": labels.get("correct_answer", None),
        "anomaly": normalized_anomaly,
        "gt_intervals": _normalize_interval_list(labels.get("gt_intervals", None)),
        "tgt": _normalize_interval_list(labels.get("tgt", None)),
    }


def validate_or_raise(record: dict[str, Any]) -> None:
    validate_unified_record(record)


def normalize_and_flatten(record: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(record)
    out["schema_version"] = SCHEMA_VERSION_V1
    out["problem_type"] = normalize_problem_type(out.get("problem_type", ""))
    out["duration"] = float(out.get("duration", 0.0))
    out["zoomin_intervals"] = (
        _normalize_interval_list(out.get("zoomin_intervals", [])) or []
    )
    out["labels"] = _normalize_labels(out.get("labels", {}))

    anomaly = out["labels"].get("anomaly")
    out["anomaly_type"] = anomaly.get("type") if isinstance(anomaly, dict) else None
    out["anomaly_start_time"] = (
        float(anomaly.get("start")) if isinstance(anomaly, dict) else None
    )
    out["anomaly_end_time"] = (
        float(anomaly.get("end")) if isinstance(anomaly, dict) else None
    )

    out["correct_answer"] = out["labels"].get("correct_answer", None)
    out["gt_intervals"] = out["labels"].get("gt_intervals", None)
    out["tgt"] = out["labels"].get("tgt", None)

    validate_or_raise(out)
    return out
