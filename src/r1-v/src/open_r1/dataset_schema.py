"""
Purpose: Define the minimal schema constraints and validation functions for unified dataset v1.

Main logic:
- Define v1 required top-level fields and allowed label fields
- Provide structural validation for interval/labels
- Provide strict validate_unified_record for unified samples

Input:
- record: Single sample dictionary

Output:
- None (returns None on success; raises ValueError on failure)
"""

from __future__ import annotations

from typing import Any


SCHEMA_VERSION_V1 = "v1"

REQUIRED_TOP_LEVEL_KEYS = {
    "schema_version",
    "path",
    "duration",
    "problem",
    "problem_type",
    "solution",
    "data_type",
    "labels",
    "zoomin_intervals",
}

ALLOWED_LABEL_KEYS = {
    "correct_answer",
    "anomaly",
    "gt_intervals",
    "tgt",
}

CANONICAL_PROBLEM_TYPES = {
    "multiple_choice",
    "open_ended",
    "anomaly_detection",
}


def _is_interval(value: Any) -> bool:
    return (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and isinstance(value[0], (int, float))
        and isinstance(value[1], (int, float))
    )


def _validate_interval_list(value: Any, field_name: str) -> None:
    if value is None:
        return
    if not isinstance(value, list):
        raise ValueError(f"{field_name} must be a list or null")
    for item in value:
        if not _is_interval(item):
            raise ValueError(
                f"{field_name} must contain [start, end] numeric intervals"
            )


def _validate_labels(labels: Any) -> None:
    if not isinstance(labels, dict):
        raise ValueError("labels must be an object")

    unknown = set(labels.keys()) - ALLOWED_LABEL_KEYS
    if unknown:
        raise ValueError(f"labels contains unsupported keys: {sorted(unknown)}")

    anomaly = labels.get("anomaly", None)
    if anomaly is not None:
        if not isinstance(anomaly, dict):
            raise ValueError("labels.anomaly must be an object or null")
        required = {"type", "start", "end"}
        if not required.issubset(set(anomaly.keys())):
            raise ValueError("labels.anomaly must contain keys: type/start/end")
        if not isinstance(anomaly["type"], str):
            raise ValueError("labels.anomaly.type must be a string")
        if not isinstance(anomaly["start"], (int, float)) or not isinstance(
            anomaly["end"], (int, float)
        ):
            raise ValueError("labels.anomaly.start/end must be numeric")

    _validate_interval_list(labels.get("gt_intervals", None), "labels.gt_intervals")
    _validate_interval_list(labels.get("tgt", None), "labels.tgt")


def validate_unified_record(record: Any) -> None:
    if not isinstance(record, dict):
        raise ValueError("record must be an object")

    missing = REQUIRED_TOP_LEVEL_KEYS - set(record.keys())
    if missing:
        raise ValueError(f"record missing required keys: {sorted(missing)}")

    if "meta" in record:
        raise ValueError("meta is not allowed in unified v1 schema")

    if str(record.get("schema_version", "")).strip() != SCHEMA_VERSION_V1:
        raise ValueError("schema_version must be 'v1'")

    if not isinstance(record.get("path"), str) or not record["path"].strip():
        raise ValueError("path must be a non-empty string")
    if not isinstance(record.get("problem"), str) or not record["problem"].strip():
        raise ValueError("problem must be a non-empty string")
    if not isinstance(record.get("solution"), str) or not record["solution"].strip():
        raise ValueError("solution must be a non-empty string")
    if not isinstance(record.get("data_type"), str) or not record["data_type"].strip():
        raise ValueError("data_type must be a non-empty string")

    if not isinstance(record.get("duration"), (int, float)):
        raise ValueError("duration must be numeric")

    problem_type = str(record.get("problem_type", "")).strip()
    if problem_type not in CANONICAL_PROBLEM_TYPES:
        raise ValueError(
            "problem_type must be one of: multiple_choice/open_ended/anomaly_detection"
        )

    _validate_labels(record.get("labels"))
    _validate_interval_list(record.get("zoomin_intervals"), "zoomin_intervals")
