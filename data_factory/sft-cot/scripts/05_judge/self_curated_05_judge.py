#!/usr/bin/env python3
"""
Purpose: self_curated-specific LLM judge — perform semantic quality review on hard-pass samples (composition multiple_choice / open_ended and anomaly branch prompts).

Main logic:
- Read hard_pass.ndjson (pass output of 41_filter/self_curated_cot_hard_rules)
- Pick composition / anomaly judge prompt by dataset_type (from self_curated_prompts.py)
- Call the LLM API (DeepSeek / Compass) to get JSON scoring
- Output judge_cache.ndjson + statistics

Input:
- --input_hard_pass_jsonl: hard_pass.ndjson from script 41
- --output_dir: Output directory

Output:
- [output_dir]/judge/judge_cache.ndjson
- [output_dir]/judge/judge_stats.json
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_prompts_dir = str(Path(__file__).resolve().parents[2] / "prompts")
if _prompts_dir not in sys.path:
    sys.path.insert(0, _prompts_dir)
from self_curated_prompts import (
    JUDGE_PROMPT_ANOMALY,
    JUDGE_PROMPT_COMPOSITION,
    JUDGE_PROMPT_COMPOSITION_OPEN_ENDED,
)

THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
INTERVAL_RE = re.compile(
    r"<interval>\s*\[\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*\]\s*</interval>",
    re.IGNORECASE,
)
MCQ_ANSWER_RE = re.compile(r"<answer>\s*([A-Za-z])\s*</answer>", re.IGNORECASE)
OPEN_ENDED_ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)
ANOMALY_ANSWER_RE = re.compile(
    r"<answer>\s*(type\s*=\s*(?:audio_only|video_only|both)\s*;\s*interval\s*=\s*\[\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*\])\s*</answer>",
    re.IGNORECASE,
)

DEFAULT_OFFICIAL_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_COMPASS_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_OFFICIAL_MODEL = "deepseek-chat"
DEFAULT_COMPASS_MODEL = "DeepSeek-V3.2"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ensure_parent(p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if isinstance(obj, dict):
                yield obj


def extract_assistant_text(messages: list, idx: int) -> str:
    if not isinstance(messages, list) or idx >= len(messages):
        return ""
    msg = messages[idx]
    if not isinstance(msg, dict):
        return ""
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            str(p.get("text", ""))
            for p in content
            if isinstance(p, dict) and p.get("type") == "text"
        )
    return ""


def extract_message_text(messages: list, idx: int) -> str:
    if not isinstance(messages, list) or idx >= len(messages):
        return ""
    msg = messages[idx]
    if not isinstance(msg, dict):
        return ""
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            str(p.get("text", ""))
            for p in content
            if isinstance(p, dict) and p.get("type") == "text"
        )
    return ""


def extract_think(text: str) -> str:
    m = THINK_RE.findall(text or "")
    return m[0].strip() if m else ""


def iou(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    lo = max(a[0], b[0])
    hi = min(a[1], b[1])
    inter = max(0.0, hi - lo)
    union = max(0.0, a[1] - a[0]) + max(0.0, b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def parse_anomaly_answer(text: str) -> Tuple[Optional[str], Optional[List[float]]]:
    m = ANOMALY_ANSWER_RE.search(text or "")
    if not m:
        return None, None
    atype = "audio_only"
    full = m.group(1).lower()
    if "video_only" in full:
        atype = "video_only"
    elif "both" in full:
        atype = "both"
    elif "audio_only" in full:
        atype = "audio_only"
    try:
        s, e = float(m.group(2)), float(m.group(3))
        return atype, [s, e]
    except Exception:
        return atype, None


def get_composition_problem_type(sample: Dict[str, Any]) -> str:
    raw = str(sample.get("problem_type", "multiple_choice")).strip().lower()
    if raw in {"multiple_choice", "open_ended"}:
        return raw
    return "multiple_choice"


def parse_open_ended_answer(text: str) -> str:
    matches = OPEN_ENDED_ANSWER_RE.findall(text or "")
    if not matches:
        return ""
    return str(matches[0]).strip()


def build_judge_input_composition(record: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    sample = record.get("sample", record)
    messages = sample.get("messages", [])
    stage1_text = extract_assistant_text(messages, 2)
    stage2_text = extract_assistant_text(messages, 4)
    question = extract_message_text(messages, 1)[:500]
    problem_type = get_composition_problem_type(sample)

    if problem_type == "open_ended":
        payload = {
            "id": sample.get("id"),
            "question": question,
            "reference_answer": str(sample.get("correct_answer", "")).strip(),
            "pred_answer": parse_open_ended_answer(stage2_text or stage1_text or ""),
            "segment_description": str(
                ((sample.get("hindsight_trace") or {}).get("source") or {}).get(
                    "segment_description", ""
                )
            ).strip(),
            "think_stage1": extract_think(stage1_text),
            "think_stage2": extract_think(stage2_text),
            "duration": sample.get("duration"),
            "gt_intervals": sample.get("gt_intervals"),
            "zoomin_interval": sample.get("zoomin_interval"),
        }
        return JUDGE_PROMPT_COMPOSITION_OPEN_ENDED, payload

    correct = str(sample.get("correct_answer", "")).strip().upper()
    pred_answers = MCQ_ANSWER_RE.findall(stage2_text or stage1_text or "")
    pred = str(pred_answers[0]).strip().upper() if pred_answers else ""

    payload = {
        "id": sample.get("id"),
        "question": question,
        "correct_answer": correct,
        "pred_answer": pred,
        "think_stage1": extract_think(stage1_text),
        "think_stage2": extract_think(stage2_text),
        "duration": sample.get("duration"),
        "gt_intervals": sample.get("gt_intervals"),
        "zoomin_interval": sample.get("zoomin_interval"),
    }
    return JUDGE_PROMPT_COMPOSITION, payload


def build_judge_input_anomaly(record: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    sample = record.get("sample", record)
    messages = sample.get("messages", [])
    stage1_text = extract_assistant_text(messages, 2)
    stage2_text = extract_assistant_text(messages, 4)

    gt_type = str(sample.get("anomaly_type", "audio_only"))
    gt_ivs = sample.get("gt_intervals", [])
    gt_iv = gt_ivs[0] if isinstance(gt_ivs, list) and gt_ivs else [0, 0]

    final_text = stage2_text or stage1_text
    pred_type, pred_iv = parse_anomaly_answer(final_text)

    iv_iou = 0.0
    if pred_iv and len(gt_iv) >= 2:
        iv_iou = iou((gt_iv[0], gt_iv[1]), (pred_iv[0], pred_iv[1]))

    payload = {
        "id": sample.get("id"),
        "question": "Identify the anomaly type and its time range in the video.",
        "gt_type": gt_type,
        "pred_type": pred_type or "",
        "gt_interval": gt_iv,
        "pred_interval": pred_iv or [],
        "interval_iou": round(iv_iou, 4),
        "think_stage1": extract_think(stage1_text),
        "think_stage2": extract_think(stage2_text),
        "duration": sample.get("duration"),
    }
    return JUDGE_PROMPT_ANOMALY, payload


def parse_json_from_response(text: str) -> Dict[str, Any]:
    s = (text or "").strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"\{.*\}", s, flags=re.DOTALL)
    if m:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict):
            return obj
    raise ValueError("no json object found in judge response")


def resolve_api_config(args: argparse.Namespace) -> Dict[str, str]:
    """Resolve API key/base_url for custom, compass, and official routes."""
    if args.api_key is not None or args.base_url is not None:
        api_key = (
            args.api_key
            or os.environ.get("DEEPSEEK_API_KEY")
            or os.environ.get("COMPASS_API_KEY")
            or ""
        )
        base_url = (
            args.base_url
            or os.environ.get("DEEPSEEK_BASE_URL")
            or os.environ.get("COMPASS_BASE_URL")
            or DEFAULT_OFFICIAL_BASE_URL
        )
        return {
            "api_key": str(api_key).strip(),
            "base_url": str(base_url).strip(),
            "route_used": "custom",
        }

    compass_api_key = args.compass_api_key or os.environ.get("COMPASS_API_KEY") or ""
    compass_base_url = (
        args.compass_base_url
        or os.environ.get("COMPASS_BASE_URL")
        or DEFAULT_COMPASS_BASE_URL
    )
    official_api_key = args.official_api_key or os.environ.get("DEEPSEEK_API_KEY") or ""
    official_base_url = (
        args.official_base_url
        or os.environ.get("DEEPSEEK_BASE_URL")
        or DEFAULT_OFFICIAL_BASE_URL
    )

    if str(compass_api_key).strip():
        return {
            "api_key": str(compass_api_key).strip(),
            "base_url": str(compass_base_url).strip(),
            "route_used": "compass",
        }
    if str(official_api_key).strip():
        return {
            "api_key": str(official_api_key).strip(),
            "base_url": str(official_base_url).strip(),
            "route_used": "official",
        }
    return {
        "api_key": "",
        "base_url": str(compass_base_url or official_base_url).strip(),
        "route_used": "none",
    }


def resolve_model(model_arg: Optional[str], route_used: str) -> str:
    model = str(model_arg or "").strip()
    if model and model.lower() != "auto":
        return model
    if route_used == "compass":
        return DEFAULT_COMPASS_MODEL
    return DEFAULT_OFFICIAL_MODEL


def call_judge_api(
    *,
    system_prompt: str,
    user_payload: Dict[str, Any],
    api_key: str,
    base_url: str,
    model: str,
    max_tokens: int,
    temperature: float,
    timeout_s: float,
    max_retries: int,
    retry_delay_s: float,
) -> Dict[str, Any]:
    import httpx

    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "response_format": {"type": "json_object"},
    }

    last_err = ""
    for attempt in range(max(1, max_retries)):
        try:
            with httpx.Client(timeout=timeout_s) as client:
                resp = client.post(
                    f"{base_url}/chat/completions", headers=headers, json=body
                )
                resp.raise_for_status()
                data = resp.json()
                text = data["choices"][0]["message"]["content"]
                return parse_json_from_response(text)
        except Exception as e:
            last_err = str(e)
            if attempt < max_retries - 1:
                time.sleep(retry_delay_s * (attempt + 1))
    raise RuntimeError(f"Judge API failed after {max_retries} attempts: {last_err}")


def main() -> None:
    p = argparse.ArgumentParser(description="self_curated LLM judge")
    p.add_argument("--input_hard_pass_jsonl", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    # Legacy single-route args (kept for compatibility)
    p.add_argument("--api_key", type=str, default=None)
    p.add_argument("--base_url", type=str, default=None)
    # Explicit route args, aligned with other DeepSeek judge scripts
    p.add_argument("--compass_api_key", type=str, default=None)
    p.add_argument("--compass_base_url", type=str, default=None)
    p.add_argument("--official_api_key", type=str, default=None)
    p.add_argument("--official_base_url", type=str, default=None)
    p.add_argument("--model", type=str, default="auto")
    p.add_argument("--max_tokens", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--timeout_s", type=float, default=60.0)
    p.add_argument("--max_retries", type=int, default=3)
    p.add_argument("--retry_delay_s", type=float, default=2.0)
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("--max_samples", type=int, default=0)
    p.add_argument("--checkpoint_interval", type=int, default=50)
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--mock_mode", action="store_true", help="Return mock scores without API calls"
    )
    args = p.parse_args()

    api_cfg = resolve_api_config(args)
    api_key = api_cfg["api_key"]
    base_url = api_cfg["base_url"]
    route_used = api_cfg["route_used"]
    model_name = resolve_model(args.model, route_used)

    if not args.mock_mode and not api_key:
        raise SystemExit(
            "[ERROR] Missing API key. Provide one of: --api_key / --compass_api_key / "
            "--official_api_key or export COMPASS_API_KEY / DEEPSEEK_API_KEY"
        )

    judge_dir = Path(args.output_dir) / "judge"
    judge_dir.mkdir(parents=True, exist_ok=True)
    cache_path = judge_dir / "judge_cache.ndjson"
    stats_path = judge_dir / "judge_stats.json"
    ckpt_path = judge_dir / "checkpoint.judge.json"

    completed_ids: set = set()
    if args.resume and cache_path.exists():
        for rec in iter_jsonl(cache_path):
            sid = rec.get("id", "")
            if sid:
                completed_ids.add(sid)
        print(f"[resume] loaded {len(completed_ids)} completed from cache")

    records = list(iter_jsonl(Path(args.input_hard_pass_jsonl)))
    pending = []
    for rec in records:
        sid = rec.get("id") or (rec.get("sample", {}) or {}).get("id", "")
        if sid and sid not in completed_ids:
            pending.append(rec)
    if args.max_samples > 0:
        pending = pending[: args.max_samples]
    print(f"[INFO] total={len(records)}, pending={len(pending)}")

    stats = {
        "total": len(records),
        "pending": len(pending),
        "succeeded": 0,
        "failed": 0,
        "by_type": {},
    }

    def judge_one(rec: Dict[str, Any]) -> Dict[str, Any]:
        sample = rec.get("sample", rec)
        sid = str(sample.get("id", "")).strip()
        dt = str(sample.get("dataset_type", "")).strip().lower()

        try:
            if dt == "composition":
                sys_prompt, payload = build_judge_input_composition(rec)
            elif dt == "anomaly":
                sys_prompt, payload = build_judge_input_anomaly(rec)
            else:
                raise ValueError(f"unknown dataset_type: {dt}")

            if args.mock_mode:
                judge_result = {
                    "overall_score": 7.0,
                    "decision": "accept",
                    "brief_rationale": "mock mode",
                    "reasoning_quality": 7,
                }
            else:
                judge_result = call_judge_api(
                    system_prompt=sys_prompt,
                    user_payload=payload,
                    api_key=api_key,
                    base_url=base_url,
                    model=model_name,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    timeout_s=args.timeout_s,
                    max_retries=args.max_retries,
                    retry_delay_s=args.retry_delay_s,
                )

            return {
                "id": sid,
                "dataset_type": dt,
                "status": "ok",
                "checked_at": utc_now_iso(),
                "model_used": model_name,
                "route_used": route_used,
                "judge": judge_result,
                "input": payload,
            }
        except Exception as e:
            return {
                "id": sid,
                "dataset_type": dt,
                "status": "error",
                "checked_at": utc_now_iso(),
                "error": str(e)[:500],
            }

    processed = 0
    max_workers = max(1, int(args.concurrency))

    with cache_path.open("a", encoding="utf-8") as f_cache:
        if max_workers == 1:
            for rec in pending:
                output = judge_one(rec)
                dt = str(output.get("dataset_type", "")).strip().lower() or "unknown"

                if output.get("status") == "ok":
                    stats["succeeded"] += 1
                else:
                    stats["failed"] += 1

                f_cache.write(json.dumps(output, ensure_ascii=False) + "\n")
                f_cache.flush()
                stats["by_type"][dt] = stats["by_type"].get(dt, 0) + 1

                processed += 1
                if processed % args.checkpoint_interval == 0:
                    with ckpt_path.open("w", encoding="utf-8") as fc:
                        json.dump(
                            {"processed": processed, "stats": stats}, fc, indent=2
                        )
                        fc.write("\n")
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = [pool.submit(judge_one, rec) for rec in pending]
                for fut in as_completed(futures):
                    output = fut.result()
                    dt = (
                        str(output.get("dataset_type", "")).strip().lower() or "unknown"
                    )

                    if output.get("status") == "ok":
                        stats["succeeded"] += 1
                    else:
                        stats["failed"] += 1

                    f_cache.write(json.dumps(output, ensure_ascii=False) + "\n")
                    f_cache.flush()
                    stats["by_type"][dt] = stats["by_type"].get(dt, 0) + 1

                    processed += 1
                    if processed % args.checkpoint_interval == 0:
                        with ckpt_path.open("w", encoding="utf-8") as fc:
                            json.dump(
                                {"processed": processed, "stats": stats}, fc, indent=2
                            )
                            fc.write("\n")

    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(f"[DONE] judge: succeeded={stats['succeeded']}, failed={stats['failed']}")
    print(f"[OUT] cache={cache_path}, stats={stats_path}")


if __name__ == "__main__":
    main()
