#!/usr/bin/env python3
"""
Purpose: Use DeepSeek to semantically review and score FineVideo online video CoT samples.

Main logic:
- Read FineVideo hard_pass.ndjson and build FineVideo-specific review inputs
- Call DeepSeek (supports Compass primary/secondary fallback + official API fallback)
- Stream-write judge_cache with checkpoint resume

Input:
- --input_hard_pass_jsonl: FineVideo hard_pass.ndjson
- --output_dir: Output directory

Output:
- [judge/judge_cache.ndjson]: Scoring results
- [judge/checkpoint.judge.json]: Checkpoint
- [judge/judge_stats.json]: Statistics
"""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:
    from openai import OpenAI
except Exception as exc:
    raise RuntimeError("openai package is required for DeepSeek judge script") from exc

THINK_RE = re.compile(r"<think>(.*?)</think>", flags=re.DOTALL | re.IGNORECASE)
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", flags=re.DOTALL | re.IGNORECASE)


@dataclass
class JudgeConfig:
    input_hard_pass_jsonl: str
    output_dir: str
    run_name: str
    prompt_file: str
    config: Optional[str]
    compass_api_key: str
    compass_base_url: str
    compass_model: str
    official_api_key: str
    official_base_url: str
    official_model: str
    temperature: float
    max_tokens: int
    timeout_s: float
    concurrency: int
    max_retries: int
    retry_delay_s: float
    checkpoint_interval: int
    max_samples: int
    resume: bool
    mock_mode: bool


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as tmp:
        json.dump(payload, tmp, ensure_ascii=False, indent=2)
        tmp.write("\n")
        tmp_path = Path(tmp.name)
    os.replace(tmp_path, path)


def parse_bool(v: Any, default: bool) -> bool:
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in {"1", "true", "yes", "y", "on"}:
            return True
        if s in {"0", "false", "no", "n", "off"}:
            return False
    return default


def load_config_file(path: Optional[str]) -> Dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"config not found: {path}")
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else {}
    out: Dict[str, Any] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or ":" not in s:
            continue
        k, v = s.split(":", 1)
        key = k.strip()
        raw = v.strip().strip('"').strip("'")
        low = raw.lower()
        if low in {"true", "false"}:
            out[key] = low == "true"
            continue
        try:
            if "." in raw:
                out[key] = float(raw)
            else:
                out[key] = int(raw)
            continue
        except Exception:
            out[key] = raw
    return out


def parse_json_object(text: str) -> Dict[str, Any]:
    s = (text or "").strip()
    if not s:
        raise ValueError("empty model output")
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"\{.*\}", s, flags=re.DOTALL)
    if not m:
        raise ValueError("no json object found")
    obj = json.loads(m.group(0))
    if not isinstance(obj, dict):
        raise ValueError("parsed output is not json object")
    return obj


def get_text_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: List[str] = []
        for item in content:
            if isinstance(item, dict) and str(item.get("type")) == "text":
                chunks.append(str(item.get("text", "")))
        return "\n".join(chunks)
    return ""


def extract_think(text: str) -> str:
    m = THINK_RE.findall(text or "")
    return str(m[0]).strip() if m else ""


def extract_answer(text: str) -> str:
    m = ANSWER_RE.findall(text or "")
    return str(m[0]).strip() if m else ""


def clamp01(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
    except Exception:
        return default
    return max(0.0, min(1.0, v))


OVERALL_WEIGHTS = {
    "evidence_grounding": 0.30,
    "reasoning_quality": 0.30,
    "hallucination_risk": 0.15,
    "stage_consistency": 0.25,
}


def compute_overall(
    evidence: float, reasoning: float, hallu: float, consistency: float
) -> float:
    w = OVERALL_WEIGHTS
    return (
        w["evidence_grounding"] * evidence
        + w["reasoning_quality"] * reasoning
        + w["hallucination_risk"] * (1.0 - hallu)
        + w["stage_consistency"] * consistency
    )


def parse_answer_equivalent(obj: Dict[str, Any]) -> Optional[bool]:
    for key in ["answer_equivalent", "answer_is_equivalent"]:
        if key not in obj:
            continue
        v = obj.get(key)
        if isinstance(v, bool):
            return v
        if isinstance(v, (int, float)):
            return bool(int(v))
        if isinstance(v, str):
            s = v.strip().lower()
            if s in {"1", "true", "yes", "y", "equivalent"}:
                return True
            if s in {"0", "false", "no", "n", "not_equivalent", "mismatch"}:
                return False
    return None


def derive_decision(
    overall: float, hallu_risk: float, answer_equivalent: Optional[bool]
) -> str:
    if answer_equivalent is False:
        return "reject"
    if overall < 0.45 or hallu_risk > 0.85:
        return "reject"
    if overall >= 0.70 and hallu_risk <= 0.55:
        return "keep_high"
    return "keep_mid"


def normalize_judge_output(obj: Dict[str, Any]) -> Dict[str, Any]:
    evidence = clamp01(obj.get("evidence_grounding_score"), 0.0)
    reasoning = clamp01(obj.get("reasoning_quality_score"), 0.0)
    hallu = clamp01(obj.get("hallucination_risk_score"), 1.0)
    consistency = clamp01(obj.get("stage_consistency_score"), 0.0)
    answer_equivalent = parse_answer_equivalent(obj)
    overall_val = compute_overall(evidence, reasoning, hallu, consistency)
    decision = derive_decision(overall_val, hallu, answer_equivalent)
    reasons = obj.get("reasons")
    if not isinstance(reasons, list):
        reasons = ["no_reason_from_model"]
    reasons = [str(r)[:240] for r in reasons if str(r).strip()][:4]
    if not reasons:
        reasons = ["empty_reason_from_model"]
    return {
        "overall_score": round(overall_val, 6),
        "evidence_grounding_score": round(evidence, 6),
        "reasoning_quality_score": round(reasoning, 6),
        "hallucination_risk_score": round(hallu, 6),
        "stage_consistency_score": round(consistency, 6),
        "answer_equivalent": answer_equivalent,
        "decision": decision,
        "reasons": reasons,
    }


# ---------------------------------------------------------------------------
# FineVideo payload builder (3-turn answer-only + 5-turn tool-use)
# ---------------------------------------------------------------------------


def build_user_payload(pass_record: Dict[str, Any]) -> Dict[str, Any]:
    """Build judge payload for FineVideo mixed topology samples."""
    sample = (
        pass_record.get("sample", {})
        if isinstance(pass_record.get("sample"), dict)
        else {}
    )
    hard_filter = (
        pass_record.get("hard_filter", {})
        if isinstance(pass_record.get("hard_filter"), dict)
        else {}
    )
    features = (
        hard_filter.get("features", {})
        if isinstance(hard_filter.get("features"), dict)
        else {}
    )

    messages = sample.get("messages", [])
    stage1_text = ""
    stage2_text = ""
    if isinstance(messages, list) and len(messages) >= 3:
        msg = messages[2]
        if isinstance(msg, dict) and str(msg.get("role")) == "assistant":
            stage1_text = get_text_content(msg.get("content"))
    if isinstance(messages, list) and len(messages) >= 5:
        msg = messages[4]
        if isinstance(msg, dict) and str(msg.get("role")) == "assistant":
            stage2_text = get_text_content(msg.get("content"))

    is_tooluse = bool(stage2_text.strip())
    final_text = stage2_text if is_tooluse else stage1_text

    user_text = ""
    if isinstance(messages, list) and len(messages) >= 2:
        msg = messages[1]
        if isinstance(msg, dict):
            user_text = get_text_content(msg.get("content"))

    question = user_text.strip()[:2000]

    return {
        "id": sample.get("id"),
        "modality": "video",
        "problem_type": sample.get("problem_type"),
        "correct_answer": sample.get("correct_answer"),
        "predicted_answer": extract_answer(final_text),
        "question": question,
        "video_path": sample.get("video_path"),
        "think": extract_think(final_text),
        "stage1_mode": str(
            sample.get("stage1_mode") or ("interval" if is_tooluse else "answer")
        )
        .strip()
        .lower(),
        "zoom_interval": sample.get("zoomin_interval"),
        "stage1_think": extract_think(stage1_text),
        "stage2_think": extract_think(stage2_text),
        "is_tooluse": is_tooluse,
        "hard_features": {
            "think_chars": features.get("think_chars"),
            "think_repetition_ratio": features.get("think_repetition_ratio"),
        },
    }


# ---------------------------------------------------------------------------
# DeepSeek call / judge logic
# ---------------------------------------------------------------------------


def iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fin:
        for line in fin:
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if isinstance(obj, dict):
                yield obj


def load_checkpoint(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {
            "step_name": "filter_finevideo_online_cot_deepseek_judge",
            "updated_at": utc_now_iso(),
            "completed_ids": [],
            "stats": {
                "processed": 0,
                "succeeded": 0,
                "failed": 0,
                "model_used": {},
                "error_types": {},
            },
        }
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    return obj if isinstance(obj, dict) else {}


def detect_error_type(message: str) -> str:
    s = (message or "").lower()
    if "rate" in s or "quota" in s or "429" in s:
        return "quota_or_rate_limit"
    if "timeout" in s:
        return "timeout"
    if "json" in s:
        return "non_json_output"
    if "model" in s and ("not found" in s or "unsupported" in s):
        return "model_not_available"
    return "runtime_error"


def call_model_once(
    client: OpenAI,
    cfg: JudgeConfig,
    model: str,
    system_prompt: str,
    user_payload: Dict[str, Any],
) -> Tuple[str, Optional[str]]:
    response = client.chat.completions.create(
        model=model,
        temperature=cfg.temperature,
        max_tokens=cfg.max_tokens,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ],
        extra_body={"chat_template_kwargs": {"thinking": False}},
    )
    msg = response.choices[0].message
    content = msg.content if isinstance(msg.content, str) else str(msg.content)
    reasoning = getattr(msg, "reasoning_content", None)
    return content, reasoning


def judge_one(
    record: Dict[str, Any],
    cfg: JudgeConfig,
    system_prompt: str,
    compass_client: Optional[OpenAI],
    official_client: Optional[OpenAI],
) -> Dict[str, Any]:
    sid = str(record.get("id") or record.get("sample", {}).get("id") or "")
    payload = build_user_payload(record)

    if cfg.mock_mode:
        think_chars = int(payload.get("hard_features", {}).get("think_chars") or 0)
        evidence = 0.78
        reasoning = 0.80 if think_chars >= 150 else 0.66
        hallu = 0.25
        consistency = 0.70
        normalized = normalize_judge_output(
            {
                "evidence_grounding_score": evidence,
                "reasoning_quality_score": reasoning,
                "hallucination_risk_score": hallu,
                "stage_consistency_score": consistency,
                "reasons": ["mock_mode_scored"],
            }
        )
        return {
            "id": sid,
            "status": "ok",
            "checked_at": utc_now_iso(),
            "model_used": "mock-mode",
            "route_used": "mock",
            "attempts": 1,
            "judge": normalized,
            "raw": {
                "content": json.dumps(normalized, ensure_ascii=False),
                "reasoning_content": "mock_reasoning",
            },
            "input": payload,
        }

    routes: List[Tuple[str, OpenAI, str]] = []
    if compass_client is not None:
        routes.append(("compass", compass_client, cfg.compass_model))
    if official_client is not None:
        routes.append(("official", official_client, cfg.official_model))
    if not routes:
        return {
            "id": sid,
            "status": "failed",
            "checked_at": utc_now_iso(),
            "attempts": 0,
            "error_type": "missing_api_credentials",
            "error_message": "no api credentials provided",
            "input": payload,
        }

    last_error = ""
    for attempt in range(1, cfg.max_retries + 1):
        for route_name, client, model in routes:
            try:
                content, reasoning = call_model_once(
                    client, cfg, model, system_prompt, payload
                )
                parsed = parse_json_object(content)
                normalized = normalize_judge_output(parsed)
                return {
                    "id": sid,
                    "status": "ok",
                    "checked_at": utc_now_iso(),
                    "model_used": model,
                    "route_used": route_name,
                    "attempts": attempt,
                    "judge": normalized,
                    "raw": {"content": content, "reasoning_content": reasoning},
                    "input": payload,
                }
            except Exception as exc:
                last_error = f"[{route_name}:{model}] {exc}"
                continue
        if attempt < cfg.max_retries:
            time.sleep(max(0.0, cfg.retry_delay_s))

    err_type = detect_error_type(last_error)
    return {
        "id": sid,
        "status": "failed",
        "checked_at": utc_now_iso(),
        "attempts": cfg.max_retries,
        "error_type": err_type,
        "error_message": last_error[:1200],
        "input": payload,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="DeepSeek CoT judge for FineVideo online video QA hard-pass pool"
    )
    parser.add_argument("--input_hard_pass_jsonl", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--run_name", default="full")
    parser.add_argument(
        "--prompt_file",
        default="data_factory/sft-cot/prompts/deepseek_finevideo_online_judge_prompt.md",
    )
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--compass_api_key", default=os.environ.get("COMPASS_API_KEY", "")
    )
    parser.add_argument(
        "--compass_base_url",
        default=os.environ.get(
            "COMPASS_BASE_URL", "https://api.deepseek.com/v1"
        ),
    )
    parser.add_argument("--compass_model", default=None)
    parser.add_argument(
        "--official_api_key", default=os.environ.get("DEEPSEEK_API_KEY", "")
    )
    parser.add_argument(
        "--official_base_url",
        default=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
    )
    parser.add_argument("--official_model", default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--max_tokens", type=int, default=None)
    parser.add_argument("--timeout_s", type=float, default=None)
    parser.add_argument("--concurrency", type=int, default=None)
    parser.add_argument("--max_retries", type=int, default=None)
    parser.add_argument("--retry_delay_s", type=float, default=None)
    parser.add_argument("--checkpoint_interval", type=int, default=50)
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--mock_mode", action="store_true")
    args = parser.parse_args()

    cfg_obj = load_config_file(args.config)

    cfg = JudgeConfig(
        input_hard_pass_jsonl=args.input_hard_pass_jsonl,
        output_dir=args.output_dir,
        run_name=args.run_name,
        prompt_file=args.prompt_file,
        config=args.config,
        compass_api_key=args.compass_api_key,
        compass_base_url=args.compass_base_url,
        compass_model=str(
            args.compass_model or cfg_obj.get("deepseek_model_primary", "DeepSeek-V3.2")
        ),
        official_api_key=args.official_api_key,
        official_base_url=args.official_base_url,
        official_model=str(
            args.official_model
            or cfg_obj.get("deepseek_official_model", "deepseek-chat")
        ),
        temperature=float(
            args.temperature
            if args.temperature is not None
            else cfg_obj.get("deepseek_temperature", 0.0)
        ),
        max_tokens=int(
            args.max_tokens
            if args.max_tokens is not None
            else cfg_obj.get("deepseek_max_tokens", 1024)
        ),
        timeout_s=float(
            args.timeout_s
            if args.timeout_s is not None
            else cfg_obj.get("deepseek_timeout_s", 120)
        ),
        concurrency=max(
            1,
            int(
                args.concurrency
                if args.concurrency is not None
                else cfg_obj.get("deepseek_concurrency", 6)
            ),
        ),
        max_retries=max(
            1,
            int(
                args.max_retries
                if args.max_retries is not None
                else cfg_obj.get("deepseek_max_retries", 3)
            ),
        ),
        retry_delay_s=max(
            0.0,
            float(
                args.retry_delay_s
                if args.retry_delay_s is not None
                else cfg_obj.get("deepseek_retry_delay_s", 2.0)
            ),
        ),
        checkpoint_interval=max(1, int(args.checkpoint_interval)),
        max_samples=max(0, int(args.max_samples)),
        resume=bool(args.resume),
        mock_mode=bool(args.mock_mode),
    )

    input_path = Path(cfg.input_hard_pass_jsonl)
    if not input_path.exists():
        raise FileNotFoundError(f"input not found: {input_path}")

    prompt_path = Path(cfg.prompt_file)
    if not prompt_path.exists():
        raise FileNotFoundError(f"prompt_file not found: {prompt_path}")
    system_prompt = prompt_path.read_text(encoding="utf-8")

    if not cfg.mock_mode and not (cfg.compass_api_key or cfg.official_api_key):
        raise ValueError(
            "at least one api key is required unless --mock_mode is enabled"
        )

    out_dir = Path(cfg.output_dir) / "judge"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "judge_cache.ndjson"
    checkpoint_path = out_dir / "checkpoint.judge.json"
    stats_path = out_dir / "judge_stats.json"

    if not cfg.resume:
        for p in [cache_path, checkpoint_path, stats_path]:
            if p.exists():
                raise RuntimeError(
                    f"output exists: {p}; rerun with --resume or clean outputs"
                )

    state = (
        load_checkpoint(checkpoint_path)
        if cfg.resume
        else load_checkpoint(Path("__none__"))
    )
    completed_ids = set(state.get("completed_ids", [])) if cfg.resume else set()
    stats = (
        state.get("stats", {})
        if cfg.resume
        else {
            "processed": 0,
            "succeeded": 0,
            "failed": 0,
            "model_used": {},
            "error_types": {},
        }
    )

    pending: List[Dict[str, Any]] = []
    for rec in iter_jsonl(input_path):
        sid = str(rec.get("id") or rec.get("sample", {}).get("id") or "")
        if not sid:
            continue
        if sid in completed_ids:
            continue
        pending.append(rec)
        if cfg.max_samples > 0 and len(pending) >= cfg.max_samples:
            break

    print(f"Pending: {len(pending)} (skipped {len(completed_ids)} completed)")

    lock = threading.Lock()
    compass_client = None
    official_client = None
    if not cfg.mock_mode and cfg.compass_api_key:
        compass_client = OpenAI(
            api_key=cfg.compass_api_key,
            base_url=cfg.compass_base_url,
            timeout=cfg.timeout_s,
        )
    if not cfg.mock_mode and cfg.official_api_key:
        official_client = OpenAI(
            api_key=cfg.official_api_key,
            base_url=cfg.official_base_url,
            timeout=cfg.timeout_s,
        )

    processed_this_run = 0
    with cache_path.open("a", encoding="utf-8") as fout:
        with ThreadPoolExecutor(max_workers=cfg.concurrency) as pool:
            futures = [
                pool.submit(
                    judge_one,
                    rec,
                    cfg,
                    system_prompt,
                    compass_client,
                    official_client,
                )
                for rec in pending
            ]
            for fut in as_completed(futures):
                result = fut.result()
                sid = str(result.get("id", ""))
                with lock:
                    fout.write(json.dumps(result, ensure_ascii=False) + "\n")
                    fout.flush()
                    completed_ids.add(sid)
                    stats["processed"] = int(stats.get("processed", 0)) + 1

                    if result.get("status") == "ok":
                        stats["succeeded"] = int(stats.get("succeeded", 0)) + 1
                        model = str(result.get("model_used", "unknown"))
                        m = stats.get("model_used", {})
                        if not isinstance(m, dict):
                            m = {}
                        m[model] = int(m.get(model, 0)) + 1
                        stats["model_used"] = m
                    else:
                        stats["failed"] = int(stats.get("failed", 0)) + 1
                        et = str(result.get("error_type", "runtime_error"))
                        e = stats.get("error_types", {})
                        if not isinstance(e, dict):
                            e = {}
                        e[et] = int(e.get(et, 0)) + 1
                        stats["error_types"] = e

                    processed_this_run += 1
                    state = {
                        "step_name": "filter_finevideo_online_cot_deepseek_judge",
                        "updated_at": utc_now_iso(),
                        "completed_ids": sorted(completed_ids),
                        "stats": stats,
                    }
                    if processed_this_run % cfg.checkpoint_interval == 0:
                        atomic_write_json(checkpoint_path, state)

    atomic_write_json(checkpoint_path, state)
    atomic_write_json(
        stats_path,
        {
            "step_name": "filter_finevideo_online_cot_deepseek_judge",
            "updated_at": utc_now_iso(),
            "input": str(input_path),
            "output_dir": str(out_dir),
            "stats": stats,
        },
    )

    print(
        json.dumps(
            {"status": "ok", "judge_output_dir": str(out_dir), "stats": stats},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
