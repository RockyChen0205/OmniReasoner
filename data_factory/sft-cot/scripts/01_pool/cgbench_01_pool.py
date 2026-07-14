#!/usr/bin/env python3
"""
Purpose: Build a balanced sampling pool from CG-Bench dedup samples (audio_visual full + visual_only equal share) and backfill modality and video path info.

Main logic:
- Read deduped CG-Bench and the full modality judgment result, joining by qid to derive required_modality
- Lightweight dedup on joined samples (video_uid + normalize(question))
- Keep AV full and sample VO equally; mirror AV quota by domain for VO, then approximate sub_category alignment within domain
- Apply upper bounds to VO sampling (per video / per normalized question), and output JSONL + stats (JSON/MD)

Input:
- --cgbench_dedup_json: Deduped CG-Bench JSON
- --cgbench_modalities_json: Full CG-Bench JSON with required_modality
- --cgbench_video_root: CG-Bench video root (used to resolve video_uid -> real video path)
- --seed: Random seed
- --max_vo_per_video: Maximum entries kept per video during VO sampling
- --max_vo_per_question_norm: Maximum entries kept per normalized question during VO sampling

Output:
- [output_jsonl]: Balanced sampling pool JSONL (samples only)
- [stats_json]: Machine-readable statistics
- [stats_md]: Human-readable report
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".avi"}


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj: Any) -> None:
    ensure_parent(path)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    ensure_parent(path)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False))
            f.write("\n")
            n += 1
    return n


def normalize_question(text: Any) -> str:
    if not isinstance(text, str):
        return ""
    s = text.strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^a-z0-9\u4e00-\u9fff ]+", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def normalize_video_uid(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    s = value.strip()
    if not s:
        return ""
    stem = Path(s).stem
    return stem or s


def build_video_index(video_root: Path) -> Tuple[Dict[str, str], int]:
    """Build stem->absolute path index from video root."""
    if not video_root.exists() or not video_root.is_dir():
        raise FileNotFoundError(f"Invalid --cgbench_video_root: {video_root}")

    idx: Dict[str, str] = {}
    duplicate_stems = 0
    for p in video_root.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() not in VIDEO_EXTS:
            continue
        stem = p.stem
        if stem in idx:
            duplicate_stems += 1
            # Prefer shorter path for stability if duplicate appears.
            if len(str(p)) < len(idx[stem]):
                idx[stem] = str(p.resolve())
            continue
        idx[stem] = str(p.resolve())
    return idx, duplicate_stems


@dataclass
class MergedRow:
    qid: int
    video_uid: str
    question: str
    question_norm: str
    answer: str
    right_answer: str
    choices: List[str]
    clue_intervals: List[Any]
    duration: float
    domain: str
    sub_category: str
    required_modality: str
    modality_reason: str
    video_path: str

    def to_output(self) -> Dict[str, Any]:
        return {
            "id": f"cgbench:{self.video_uid}::q{self.qid}",
            "dataset_type": "cgbench",
            "problem_type": "multiple_choice",
            "qid": self.qid,
            "video_uid": self.video_uid,
            "video_path": self.video_path,
            "duration": self.duration,
            "question": self.question,
            "choices": self.choices,
            "answer": self.answer,
            "right_answer": self.right_answer,
            "clue_intervals": self.clue_intervals,
            "domain": self.domain,
            "sub_category": self.sub_category,
            "required_modality": self.required_modality,
            "modality_reason": self.modality_reason,
            "source": {
                "dataset": "cgbench_dedup",
                "qid": self.qid,
                "video_id": self.video_uid,
            },
        }


def build_modality_map(modality_json: Path) -> Dict[int, Dict[str, Any]]:
    rows = load_json(modality_json)
    if isinstance(rows, dict):
        rows = rows.get("samples", [])
    if not isinstance(rows, list):
        raise ValueError(f"Invalid modality json: {modality_json}")

    out: Dict[int, Dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        qid_raw = row.get("qid")
        try:
            qid = int(qid_raw)
        except Exception:
            continue
        out[qid] = {
            "required_modality": str(row.get("required_modality", "")).strip(),
            "modality_reason": str(row.get("modality_reason", "")).strip(),
            "video_uid": normalize_video_uid(row.get("video_uid")),
        }
    return out


def merge_rows(
    dedup_json: Path,
    modality_map: Dict[int, Dict[str, Any]],
    video_index: Dict[str, str],
) -> Tuple[List[MergedRow], Dict[str, int]]:
    rows = load_json(dedup_json)
    if isinstance(rows, dict):
        rows = rows.get("samples", [])
    if not isinstance(rows, list):
        raise ValueError(f"Invalid dedup json: {dedup_json}")

    stats = {
        "input_rows": 0,
        "missing_qid_in_modality": 0,
        "missing_video_path": 0,
        "invalid_modality": 0,
        "video_uid_mismatch": 0,
        "merged_rows": 0,
    }

    merged: List[MergedRow] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        stats["input_rows"] += 1

        try:
            qid = int(row.get("qid"))
        except Exception:
            stats["missing_qid_in_modality"] += 1
            continue

        m = modality_map.get(qid)
        if not m:
            stats["missing_qid_in_modality"] += 1
            continue

        required_modality = str(m.get("required_modality", "")).strip()
        if required_modality not in {"audio_visual", "visual_only"}:
            stats["invalid_modality"] += 1
            continue

        video_uid = normalize_video_uid(row.get("video_uid"))
        if not video_uid:
            stats["missing_video_path"] += 1
            continue
        modality_video_uid = normalize_video_uid(m.get("video_uid"))
        if modality_video_uid and modality_video_uid != video_uid:
            stats["video_uid_mismatch"] += 1

        video_path = ""
        if isinstance(row.get("video_path"), str) and row["video_path"].strip():
            p = Path(row["video_path"].strip())
            video_path = str(p.resolve()) if p.exists() else row["video_path"].strip()
        if not video_path:
            video_path = video_index.get(video_uid, "")
        if not video_path:
            stats["missing_video_path"] += 1
            continue

        choices = row.get("choices")
        if not isinstance(choices, list):
            choices = []
        choices = [str(x) for x in choices]

        clue_intervals = row.get("clue_intervals")
        if not isinstance(clue_intervals, list):
            clue_intervals = []

        duration_raw = row.get("duration")
        try:
            duration = float(duration_raw)
        except Exception:
            duration = 0.0

        q_text = str(row.get("question", "")).strip()
        merged.append(
            MergedRow(
                qid=qid,
                video_uid=video_uid,
                question=q_text,
                question_norm=normalize_question(q_text),
                answer=str(row.get("answer", "")).strip(),
                right_answer=str(row.get("right_answer", "")).strip().upper(),
                choices=choices,
                clue_intervals=clue_intervals,
                duration=duration,
                domain=str(row.get("domain", "")).strip(),
                sub_category=str(row.get("sub_category", "")).strip(),
                required_modality=required_modality,
                modality_reason=str(m.get("modality_reason", "")).strip(),
                video_path=video_path,
            )
        )

    stats["merged_rows"] = len(merged)
    return merged, stats


def dedup_by_video_question(rows: List[MergedRow]) -> Tuple[List[MergedRow], int]:
    keep_map: Dict[Tuple[str, str], MergedRow] = {}
    dup = 0
    for row in rows:
        key = (row.video_uid, row.question_norm)
        prev = keep_map.get(key)
        if prev is None:
            keep_map[key] = row
            continue
        dup += 1
        if row.qid < prev.qid:
            keep_map[key] = row
    kept = sorted(keep_map.values(), key=lambda x: x.qid)
    return kept, dup


def sample_vo_by_domain_and_subcat(
    av_rows: List[MergedRow],
    vo_rows: List[MergedRow],
    *,
    seed: int,
    max_vo_per_video: int,
    max_vo_per_question_norm: int,
) -> Tuple[List[MergedRow], Dict[str, Any]]:
    rnd = random.Random(seed)

    av_domain = Counter(r.domain for r in av_rows)
    av_sub_per_domain: Dict[str, Counter[str]] = defaultdict(Counter)
    for r in av_rows:
        av_sub_per_domain[r.domain][r.sub_category] += 1

    vo_by_domain: Dict[str, List[MergedRow]] = defaultdict(list)
    for r in vo_rows:
        vo_by_domain[r.domain].append(r)

    selected: List[MergedRow] = []
    vo_video_cnt: Counter[str] = Counter()
    vo_qnorm_cnt: Counter[str] = Counter()

    def can_take(row: MergedRow) -> bool:
        if vo_video_cnt[row.video_uid] >= max_vo_per_video:
            return False
        if vo_qnorm_cnt[row.question_norm] >= max_vo_per_question_norm:
            return False
        return True

    def take_from_bucket(bucket: List[MergedRow], n: int) -> List[MergedRow]:
        out: List[MergedRow] = []
        for row in bucket:
            if len(out) >= n:
                break
            if not can_take(row):
                continue
            out.append(row)
            vo_video_cnt[row.video_uid] += 1
            vo_qnorm_cnt[row.question_norm] += 1
        return out

    domain_shortage: Dict[str, int] = {}
    domain_selected: Dict[str, int] = {}

    for domain in sorted(av_domain.keys()):
        target = int(av_domain[domain])
        domain_candidates = list(vo_by_domain.get(domain, []))
        # Deterministic randomization before sub-bucketing.
        domain_candidates = sorted(domain_candidates, key=lambda x: x.qid)
        rnd.shuffle(domain_candidates)

        by_sub_vo: Dict[str, List[MergedRow]] = defaultdict(list)
        for row in domain_candidates:
            by_sub_vo[row.sub_category].append(row)

        picked: List[MergedRow] = []
        # Pass-1: try to mirror AV sub_category distribution.
        for subcat, quota in av_sub_per_domain[domain].most_common():
            bucket = by_sub_vo.get(subcat, [])
            if not bucket:
                continue
            got = take_from_bucket(bucket, int(quota))
            picked.extend(got)

        # Pass-2: fill remaining from same domain (hard domain quota).
        remain = target - len(picked)
        if remain > 0:
            rest = [row for row in domain_candidates if row not in picked]
            got = take_from_bucket(rest, remain)
            picked.extend(got)

        selected.extend(picked)
        domain_selected[domain] = len(picked)
        if len(picked) < target:
            domain_shortage[domain] = target - len(picked)

    if domain_shortage:
        detail = ", ".join(f"{k}:{v}" for k, v in sorted(domain_shortage.items()))
        raise RuntimeError(
            "VO sampling cannot satisfy strict domain quotas under current caps. "
            f"shortage={detail}. Consider raising --max_vo_per_video or --max_vo_per_question_norm."
        )

    stats = {
        "av_domain_quota": dict(av_domain),
        "vo_domain_selected": domain_selected,
        "vo_video_cap": max_vo_per_video,
        "vo_qnorm_cap": max_vo_per_question_norm,
    }
    return selected, stats


def render_stats_md(stats: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# CG-Bench Balanced Pool Report")
    lines.append("")
    lines.append("## Pipeline")
    lines.append("")
    lines.append("```text")
    lines.append("cgbench_dedup + cgbench_with_modalities")
    lines.append("  -> join by qid")
    lines.append("  -> dedup(video_uid + normalize(question))")
    lines.append("  -> keep AV all")
    lines.append("  -> sample VO by domain/sub_category with caps")
    lines.append("  -> balanced output")
    lines.append("```")
    lines.append("")
    lines.append("## Counts")
    lines.append("")
    for k in [
        "input_rows",
        "merged_rows",
        "after_light_dedup",
        "av_all",
        "vo_candidates",
        "vo_selected",
        "output_rows",
        "missing_video_path",
        "missing_qid_in_modality",
        "invalid_modality",
        "video_uid_mismatch",
        "duplicate_video_question_removed",
    ]:
        if k in stats:
            lines.append(f"- {k}: {stats[k]}")
    lines.append("")
    lines.append("## Domain Quota")
    lines.append("")
    quotas = stats.get("sampling", {}).get("av_domain_quota", {})
    selected = stats.get("sampling", {}).get("vo_domain_selected", {})
    for d in sorted(quotas.keys()):
        lines.append(f"- {d}: quota={quotas[d]}, selected={selected.get(d, 0)}")
    lines.append("")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build balanced CG-Bench pool for two-stage SFT generation")
    parser.add_argument(
        "--cgbench_dedup_json",
        type=Path,
        default=Path("data_factory/sft-cot/output/dedup/cgbench/cgbench_deduped.json"),
    )
    parser.add_argument(
        "--cgbench_modalities_json",
        type=Path,
        default=Path("data_factory/miscs/cg-bench_info/cgbench_with_modalities.json"),
    )
    parser.add_argument(
        "--cgbench_video_root",
        type=Path,
        required=True,
        help="Root directory that contains CG-Bench videos",
    )
    parser.add_argument(
        "--output_jsonl",
        type=Path,
        default=Path("data_factory/sft-cot/output/cgbench_balanced/balanced_pool.jsonl"),
    )
    parser.add_argument(
        "--stats_json",
        type=Path,
        default=Path("data_factory/sft-cot/output/cgbench_balanced/balanced_pool_stats.json"),
    )
    parser.add_argument(
        "--stats_md",
        type=Path,
        default=Path("data_factory/sft-cot/output/cgbench_balanced/balanced_pool_stats.md"),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_vo_per_video", type=int, default=4)
    parser.add_argument("--max_vo_per_question_norm", type=int, default=2)
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    print(f"[INFO] Building video index from: {args.cgbench_video_root}")
    video_index, dup_stems = build_video_index(args.cgbench_video_root)
    print(f"[INFO] Video index size: {len(video_index)} (duplicate stems: {dup_stems})")

    modality_map = build_modality_map(args.cgbench_modalities_json)
    merged_rows, merge_stats = merge_rows(args.cgbench_dedup_json, modality_map, video_index)

    dedup_rows, removed_dup = dedup_by_video_question(merged_rows)

    av_all = [r for r in dedup_rows if r.required_modality == "audio_visual"]
    vo_candidates = [r for r in dedup_rows if r.required_modality == "visual_only"]

    vo_selected, sampling_stats = sample_vo_by_domain_and_subcat(
        av_rows=av_all,
        vo_rows=vo_candidates,
        seed=int(args.seed),
        max_vo_per_video=int(args.max_vo_per_video),
        max_vo_per_question_norm=int(args.max_vo_per_question_norm),
    )

    output_rows = [r.to_output() for r in sorted(av_all + vo_selected, key=lambda x: (x.required_modality, x.qid))]
    n = write_jsonl(args.output_jsonl, output_rows)

    stats: Dict[str, Any] = {
        **merge_stats,
        "video_index_size": len(video_index),
        "video_index_duplicate_stems": dup_stems,
        "after_light_dedup": len(dedup_rows),
        "duplicate_video_question_removed": removed_dup,
        "av_all": len(av_all),
        "vo_candidates": len(vo_candidates),
        "vo_selected": len(vo_selected),
        "output_rows": n,
        "sampling": sampling_stats,
    }

    write_json(args.stats_json, stats)
    ensure_parent(args.stats_md)
    args.stats_md.write_text(render_stats_md(stats), encoding="utf-8")

    print("[DONE] Balanced pool built")
    print(f"[OUT] output_jsonl={args.output_jsonl}")
    print(f"[OUT] stats_json={args.stats_json}")
    print(f"[OUT] stats_md={args.stats_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
