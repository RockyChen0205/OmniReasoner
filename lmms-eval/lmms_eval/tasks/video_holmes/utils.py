"""Video-Holmes task utilities."""

import os
import random
import re
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml
from loguru import logger as eval_logger

DATASET_REPO_ID = "TencentARC/Video-Holmes"
QUESTION_TYPES = ["SR", "IMC", "TCI", "TA", "MHR", "PAR", "CTI"]

hf_home = os.getenv("HF_HOME", "~/.cache/huggingface/")
base_cache_dir = os.path.expanduser(hf_home)


with open(Path(__file__).parent / "_default_template_yaml", "r") as f:
    raw_data = f.readlines()
    safe_data = []
    for line in raw_data:
        if "!function" not in line:
            safe_data.append(line)
cache_name = yaml.safe_load("".join(safe_data))["dataset_kwargs"]["cache_dir"]


def _candidate_data_roots():
    env_root = os.getenv("VIDEO_HOLMES_DATA_ROOT")
    if env_root:
        yield Path(env_root).expanduser()

    datasets_root = os.getenv("DATASETS_ROOT")
    if datasets_root:
        root = Path(datasets_root).expanduser()
        yield root / "Video-Holmes"
        yield root / "VideoHolmes"


def _find_existing_video_dir(root: Path):
    candidates = [
        root / "videos_cropped",
        root / "video",
        root / "videos",
        root / "Benchmark" / "videos_cropped",
        root / "Benchmark" / "video",
        root / "Benchmark" / "videos",
    ]
    for candidate in candidates:
        if candidate.is_dir() and any(candidate.iterdir()):
            return str(candidate)
    return None


def _extract_local_videos_if_needed(root: Path):
    for zip_path in [root / "videos.zip", root / "Benchmark" / "videos.zip"]:
        if not zip_path.exists():
            continue
        eval_logger.info(f"[video_holmes] Extracting videos from {zip_path}...")
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(zip_path.parent)
        return _find_existing_video_dir(root)
    return None


@lru_cache(maxsize=1)
def _get_video_dir():
    """Resolve the Video-Holmes video directory from a local root or HF cache."""
    for root in _candidate_data_roots():
        video_dir = _find_existing_video_dir(root)
        if video_dir:
            eval_logger.info(f"[video_holmes] Using local videos: {video_dir}")
            return video_dir

        video_dir = _extract_local_videos_if_needed(root)
        if video_dir:
            eval_logger.info(f"[video_holmes] Using extracted local videos: {video_dir}")
            return video_dir

    from huggingface_hub import snapshot_download

    snapshot_path = snapshot_download(
        DATASET_REPO_ID, repo_type="dataset", cache_dir=base_cache_dir
    )
    snapshot_path = Path(snapshot_path)
    video_dir = _find_existing_video_dir(snapshot_path)
    if video_dir:
        return video_dir

    video_dir = _extract_local_videos_if_needed(snapshot_path)
    if video_dir:
        return video_dir

    fallback = snapshot_path / "videos_cropped"
    eval_logger.warning(f"[video_holmes] No video directory found under {snapshot_path}")
    return str(fallback)


def video_holmes_doc_to_visual(doc):
    video_dir = _get_video_dir()
    video_id = doc["video ID"]
    for ext in ["mp4", "MP4", "mkv", "webm"]:
        video_path = os.path.join(video_dir, f"{video_id}.{ext}")
        if os.path.exists(video_path):
            return [video_path]
    eval_logger.warning(
        f"[video_holmes] Video not found: {video_id}. Continuing with text-only fallback."
    )
    return []


def _build_options_str(doc):
    options_dict = doc["Options"]
    return "\n".join(f"{key}. {options_dict[key]}" for key in sorted(options_dict))


def video_holmes_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    if lmms_eval_specific_kwargs and lmms_eval_specific_kwargs.get("format") == "qwen3_vl":
        return _doc_to_text_qwen3vl(doc, lmms_eval_specific_kwargs)

    question = doc["Question"]
    options = _build_options_str(doc)
    instruct_prompt = (
        "Select the best answer to the following multiple-choice question based on the video. "
        "Respond with only the letter (A, B, C, D, E, or F) of the correct option."
    )
    post_prompt = ""
    if lmms_eval_specific_kwargs:
        post_prompt = lmms_eval_specific_kwargs.get("post_prompt", "")
    return f"{instruct_prompt}\nQuestion: {question}\n{options}\n{post_prompt}"


def _doc_to_text_qwen3vl(doc, lmms_eval_specific_kwargs=None):
    pre_prompt = lmms_eval_specific_kwargs.get("pre_prompt", "") if lmms_eval_specific_kwargs else ""
    post_prompt = lmms_eval_specific_kwargs.get("post_prompt", "") if lmms_eval_specific_kwargs else ""
    question = doc["Question"]
    options = _build_options_str(doc)
    return f"{pre_prompt}{question}\n{options}\n{post_prompt}"


def video_holmes_doc_to_messages(doc, lmms_eval_specific_kwargs=None):
    prompt = video_holmes_doc_to_text(doc, lmms_eval_specific_kwargs)
    content = []
    for video_path in video_holmes_doc_to_visual(doc):
        content.append({"type": "video", "url": video_path})
    content.append({"type": "text", "text": prompt})
    return [{"role": "user", "content": content}]


def video_holmes_doc_to_text_reasoning(doc, lmms_eval_specific_kwargs=None):
    reasoning_prompt = (
        "Please perform a detailed reasoning based on the provided video frames to answer "
        "the following multiple-choice question selecting the best option from A through F "
        "and providing your final response strictly in the format: 'Final Answer: '."
    )
    question = doc["Question"]
    options = _build_options_str(doc)
    return f"Question: {question}\n{options}\n{reasoning_prompt}"


def video_holmes_doc_to_messages_reasoning(doc, lmms_eval_specific_kwargs=None):
    prompt = video_holmes_doc_to_text_reasoning(doc, lmms_eval_specific_kwargs)
    content = []
    for video_path in video_holmes_doc_to_visual(doc):
        content.append({"type": "video", "url": video_path})
    content.append({"type": "text", "text": prompt})
    return [{"role": "user", "content": content}]


def _strip_answer_prefixes(text):
    answer_prefixes = [
        "Final Answer:",
        "Final answer:",
        "The best answer is",
        "The correct answer is",
        "The answer is",
        "The answer",
        "The best option is",
        "The correct option is",
        "Best answer:",
        "Best option:",
    ]
    for answer_prefix in answer_prefixes:
        text = re.sub(re.escape(answer_prefix), "", text, flags=re.IGNORECASE)
    return text


def _extract_choice_from_answer_tag(text, all_choices):
    tag_match = re.search(
        r"<answer>(.*?)</answer>", text, flags=re.IGNORECASE | re.DOTALL
    )
    if tag_match is None:
        return ""

    choices = "".join(all_choices)
    content = _strip_answer_prefixes(tag_match.group(1).replace("`", " ").strip())
    boundary_match = re.search(rf"\b([{choices}])\b", content, flags=re.IGNORECASE)
    if boundary_match is not None:
        return boundary_match.group(1).upper()

    fallback_match = re.search(rf"[{choices}]", content, flags=re.IGNORECASE)
    if fallback_match is not None:
        return fallback_match.group(0).upper()
    return ""


def _strip_answer_tags(text):
    return re.sub(r"<answer>.*?</answer>", " ", text, flags=re.IGNORECASE | re.DOTALL)


def parse_multi_choice_response(response, all_choices, index2ans):
    tag_choice = _extract_choice_from_answer_tag(response, all_choices)
    if tag_choice:
        return tag_choice

    response = _strip_answer_prefixes(_strip_answer_tags(response))
    for char in [",", ".", "!", "?", ";", ":", "'"]:
        response = response.strip(char)
    response = " " + response + " "

    index_ans = True
    ans_with_brack = False
    candidates = []
    for choice in all_choices:
        if f"({choice})" in response:
            candidates.append(choice)
            ans_with_brack = True

    if len(candidates) == 0:
        for choice in all_choices:
            if f"{choice} " in response:
                candidates.append(choice)

    if len(candidates) == 0:
        for choice in all_choices:
            if f"{choice}." in response:
                candidates.append(choice)

    if len(candidates) == 0 and len(response.split()) > 5:
        for index, ans in index2ans.items():
            if ans.lower() in response.lower():
                candidates.append(index)
                index_ans = False

    if len(candidates) == 0:
        pred_index = random.choice(all_choices)
    elif len(candidates) > 1:
        start_indexes = []
        if index_ans:
            if ans_with_brack:
                for can in candidates:
                    start_indexes.append(response.rfind(f"({can})"))
            else:
                for can in candidates:
                    start_indexes.append(response.rfind(f" {can} "))
        else:
            for can in candidates:
                start_indexes.append(response.lower().rfind(index2ans[can].lower()))
        pred_index = candidates[np.argmax(start_indexes)]
    else:
        pred_index = candidates[0]
    return pred_index


def video_holmes_process_results(doc, results):
    pred = results[0]
    options_dict = doc["Options"]
    all_choices = sorted(options_dict.keys())
    index2ans = {k: v for k, v in options_dict.items()}
    pred_ans = parse_multi_choice_response(pred, all_choices, index2ans)
    gt_ans = doc["Answer"]
    score = 1 if pred_ans.upper() == gt_ans.upper() else 0
    data_dict = {
        "score": score,
        "question_type": doc.get("Question Type", ""),
        "pred_answer": pred_ans,
        "answer": gt_ans,
        "video_id": doc.get("video ID", ""),
    }
    result = {"video_holmes_accuracy": data_dict}
    for qtype in QUESTION_TYPES:
        result[f"video_holmes_{qtype}"] = data_dict
    return result


def video_holmes_aggregate_accuracy(results):
    total = len(results)
    if total == 0:
        return 0.0
    correct = sum(r["score"] for r in results)
    acc = correct / total * 100
    eval_logger.info(f"Video-Holmes Overall Accuracy: {acc:.2f}% [{total} samples]")
    return acc


def _aggregate_by_question_type(results, question_type):
    subset = [r for r in results if r["question_type"] == question_type]
    if not subset:
        return 0.0
    acc = sum(r["score"] for r in subset) / len(subset) * 100
    eval_logger.info(
        f"Video-Holmes [{question_type}]: {acc:.2f}% [{len(subset)} samples]"
    )
    return acc


def video_holmes_aggregate_SR(results):
    return _aggregate_by_question_type(results, "SR")


def video_holmes_aggregate_IMC(results):
    return _aggregate_by_question_type(results, "IMC")


def video_holmes_aggregate_TCI(results):
    return _aggregate_by_question_type(results, "TCI")


def video_holmes_aggregate_TA(results):
    return _aggregate_by_question_type(results, "TA")


def video_holmes_aggregate_MHR(results):
    return _aggregate_by_question_type(results, "MHR")


def video_holmes_aggregate_PAR(results):
    return _aggregate_by_question_type(results, "PAR")


def video_holmes_aggregate_CTI(results):
    return _aggregate_by_question_type(results, "CTI")
