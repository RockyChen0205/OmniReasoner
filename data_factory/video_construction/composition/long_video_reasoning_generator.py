#!/usr/bin/env python3
"""
Long Video Reasoning Dataset Generator for FineVideo Dataset

This script synthesizes long video reasoning datasets from FineVideo annotations.
It combines multiple short video clips into longer videos and creates
questions that require both temporal localization and reasoning.

Improved version: loads metadata directly from pre-extracted JSON files and reads
video files from a specified directory, avoiding the complexity and OOM issues
caused by streaming parquet loading.
"""

import json
import random
import os
import subprocess
import tempfile
import shutil
import threading
import time
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass, field
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime


@dataclass
class VideoSegment:
    """Represents a video segment with its metadata"""

    video_name: str
    video_id: str
    start_time: float
    end_time: float
    duration: float
    metadata: Dict[str, Any]
    selected_questions: List[Dict[str, Any]]


@dataclass
class LongVideoSample:
    """Represents a long video sample with multiple segments"""

    segments: List[VideoSegment]
    questions: List[Dict[str, Any]]  # Multiple questions from different segments
    total_duration: float
    reasoning_prompts: List[str]  # One prompt per question


@dataclass
class Checkpoint:
    """Checkpoint data for resuming generation"""

    completed_indices: List[int] = field(default_factory=list)
    failed_indices: List[int] = field(default_factory=list)
    used_video_ids: List[str] = field(default_factory=list)
    total_samples: int = 0
    last_update_time: str = ""
    config_hash: str = ""  # 用于验证配置是否一致

    def to_dict(self) -> Dict[str, Any]:
        return {
            "completed_indices": self.completed_indices,
            "failed_indices": self.failed_indices,
            "used_video_ids": self.used_video_ids,
            "total_samples": self.total_samples,
            "last_update_time": self.last_update_time,
            "config_hash": self.config_hash,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Checkpoint":
        return cls(
            completed_indices=data.get("completed_indices", []),
            failed_indices=data.get("failed_indices", []),
            used_video_ids=data.get("used_video_ids", []),
            total_samples=data.get("total_samples", 0),
            last_update_time=data.get("last_update_time", ""),
            config_hash=data.get("config_hash", ""),
        )


class FineVideoLongVideoGenerator:
    """Generator for long video reasoning dataset from FineVideo"""

    def __init__(self, output_dir: str, config: Dict[str, Any] | None = None):
        """
        Initialize the generator

        Args:
            output_dir: Path to output directory (will contain videos/ folder and json file)
            config: Configuration parameters
        """
        self.output_dir = output_dir
        self.videos_dir = os.path.join(output_dir, "videos")
        self.output_file = os.path.join(output_dir, "long_video_dataset.json")
        self.rejected_samples_file = os.path.join(
            output_dir, "rejected_samples.json"
        )  # Track rejected samples
        self.checkpoint_file = os.path.join(output_dir, "checkpoint.json")
        self.config = config or self._get_default_config()
        self.finevideo_data = []
        self.used_video_ids = set()  # Track used videos to avoid repetition
        self.rejected_samples = []  # Track rejected samples for analysis

        # 源视频目录（从已提取的数据集中读取）
        self.source_videos_dir = self.config.get("source_videos_dir", "")
        self.source_metadata_file = self.config.get("source_metadata_file", "")

        # Create temporary directory for normalized video files
        self.temp_video_dir = os.path.join(output_dir, "temp_videos")
        os.makedirs(self.temp_video_dir, exist_ok=True)

        # 多线程相关
        self._lock = threading.Lock()  # 用于线程安全的操作
        # checkpoint 专用锁：
        # 需要允许“更新 checkpoint 状态后触发保存”的调用路径，避免不可重入锁导致的死锁
        self._checkpoint_lock = threading.RLock()
        self._json_lock = threading.Lock()  # JSON 文件写入锁
        self.checkpoint = Checkpoint()  # 当前 checkpoint 状态

        # 统计信息（线程安全）
        self._stats = {
            "processed_count": 0,
            "failed_count": 0,
            "rejected_count": 0,
            "durations": [],
            "segment_counts": [],
            "question_counts": [],
            "categories": defaultdict(int),
        }

    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration"""
        return {
            "total_samples": 100,
            "random_seed": 42,
            "duration_ranges": [
                (300, 600),  # 5-10 minutes
                (600, 1200),  # 10-20 minutes
                (1200, 1800),  # 20-30 minutes
            ],
            "min_questions_per_segment": 1,
            "max_questions_per_segment": 3,
            "localization_prompts": [
                "The video contains multiple unrelated segments. Please identify which segment contains the answer to the question.",
                "This is a compilation video with different scenes. Focus on the relevant segment for the question.",
                "Multiple video clips are combined. Locate the correct segment before answering.",
                "The video consists of several distinct parts. Find the part that answers the question.",
            ],
            "max_duration_limit": 1800,  # Maximum duration in seconds (30 minutes)
            # 数据源配置（从已提取的数据集加载）
            "source_videos_dir": "",  # 已提取的视频文件目录
            "source_metadata_file": "",  # 已提取的元数据 JSON 文件路径
            # 视频标准化配置 - 解决音画不同步问题
            "normalize_videos": True,  # 是否对视频进行预处理标准化
            "target_resolution": "1280x720",  # 目标分辨率 (720p)
            "target_fps": 30,  # 目标帧率
            "target_video_codec": "libopenh264",  # 视频编码器（如果有libx264可改用libx264）
            "target_audio_codec": "aac",  # 音频编码器
            "target_audio_sample_rate": 44100,  # 音频采样率
            "target_audio_channels": 2,  # 音频声道数
            "video_bitrate": "2M",  # 视频码率
            "audio_bitrate": "128k",  # 音频码率
            "use_reencode_merge": True,  # 合并时是否重新编码（更安全但更慢）
            "max_av_sync_diff": 0.1,  # 最大允许的音画同步差异（秒）
            "normalize_workers": 4,  # 预处理并行工作线程数
            # 多线程和断点续传配置
            "num_workers": 4,  # 样本处理的并行线程数
            "checkpoint_interval": 10,  # 每处理多少个样本保存一次 checkpoint
            "resume": True,  # 是否从 checkpoint 恢复
            # 重试机制配置
            "video_process_max_retries": 3,  # 视频合并处理最大重试次数
            "normalize_max_retries": 2,  # 视频标准化最大重试次数
            "json_save_max_retries": 3,  # JSON 写入最大重试次数
            "retry_delay": 2,  # 重试间隔时间（秒）
        }

    def load_finevideo_data(self) -> None:
        """
        从已提取的 JSON 文件加载 FineVideo 元数据

        要求配置中提供：
        - source_metadata_file: 元数据 JSON 文件路径（由 extract_finevideo_samples.py 生成）
        - source_videos_dir: 视频文件目录
        """
        source_metadata_file = self.config.get("source_metadata_file", "")
        source_videos_dir = self.config.get("source_videos_dir", "")

        if not source_metadata_file or not os.path.exists(source_metadata_file):
            raise ValueError(
                f"source_metadata_file 不存在或未配置: {source_metadata_file}"
            )

        if not source_videos_dir or not os.path.isdir(source_videos_dir):
            raise ValueError(f"source_videos_dir 不存在或未配置: {source_videos_dir}")

        self.source_videos_dir = source_videos_dir
        self.source_metadata_file = source_metadata_file

        print(f"从 JSON 文件加载 FineVideo 元数据: {source_metadata_file}")
        print(f"视频文件目录: {source_videos_dir}")

        # 直接加载 JSON 文件（已提取，不会 OOM）
        with open(source_metadata_file, "r", encoding="utf-8") as f:
            self.finevideo_data = json.load(f)

        print(f"成功加载 {len(self.finevideo_data)} 条元数据记录")

        # Build candidate pools
        self.build_candidate_pools()

        print("FineVideo 数据加载完成，候选池构建完成")

    def _get_config_hash(self) -> str:
        """生成配置的哈希值，用于验证 checkpoint 是否匹配"""
        import hashlib

        # 只使用影响数据生成的关键配置
        key_config = {
            "total_samples": self.config.get("total_samples"),
            "random_seed": self.config.get("random_seed"),
            "duration_ranges": self.config.get("duration_ranges"),
            "source_metadata_file": self.config.get("source_metadata_file"),
            "source_videos_dir": self.config.get("source_videos_dir"),
        }
        config_str = json.dumps(key_config, sort_keys=True)
        return hashlib.md5(config_str.encode()).hexdigest()[:16]

    def load_checkpoint(self) -> bool:
        """
        加载 checkpoint 文件

        Returns:
            是否成功加载了有效的 checkpoint
        """
        if not os.path.exists(self.checkpoint_file):
            print("未找到 checkpoint 文件，将从头开始")
            return False

        try:
            with open(self.checkpoint_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            self.checkpoint = Checkpoint.from_dict(data)

            # 验证配置哈希
            current_hash = self._get_config_hash()
            if (
                self.checkpoint.config_hash
                and self.checkpoint.config_hash != current_hash
            ):
                print(
                    f"⚠️  配置已更改（hash: {self.checkpoint.config_hash} -> {current_hash}）"
                )
                print("checkpoint 可能不兼容，建议删除 checkpoint 重新开始")
                user_input = input("是否继续使用旧 checkpoint？(y/n): ").strip().lower()
                if user_input != "y":
                    return False

            # 恢复已使用的视频 ID
            self.used_video_ids = set(self.checkpoint.used_video_ids)

            print("\n=== 从 Checkpoint 恢复 ===")
            print(f"已完成: {len(self.checkpoint.completed_indices)} 个样本")
            print(f"已失败: {len(self.checkpoint.failed_indices)} 个样本")
            print(f"已使用视频: {len(self.used_video_ids)} 个")
            print(f"上次更新: {self.checkpoint.last_update_time}")

            return True

        except Exception as e:
            print(f"加载 checkpoint 失败: {e}")
            return False

    def save_checkpoint(self, force: bool = False) -> None:
        """
        保存 checkpoint 文件

        Args:
            force: 是否强制保存（忽略间隔检查）
        """
        with self._checkpoint_lock:
            # 更新 checkpoint 数据
            self.checkpoint.used_video_ids = list(self.used_video_ids)
            self.checkpoint.total_samples = self.config.get("total_samples", 0)
            self.checkpoint.last_update_time = datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )
            self.checkpoint.config_hash = self._get_config_hash()

            try:
                # 先写入临时文件，再原子性替换
                temp_file = self.checkpoint_file + ".tmp"
                with open(temp_file, "w", encoding="utf-8") as f:
                    json.dump(
                        self.checkpoint.to_dict(), f, ensure_ascii=False, indent=2
                    )

                # 原子性替换
                os.replace(temp_file, self.checkpoint_file)

            except Exception as e:
                print(f"保存 checkpoint 失败: {e}")

    def mark_sample_completed(self, sample_index: int) -> None:
        """标记样本为已完成"""
        need_save = False
        with self._checkpoint_lock:
            if sample_index not in self.checkpoint.completed_indices:
                self.checkpoint.completed_indices.append(sample_index)

            # 检查是否需要保存 checkpoint（在锁外执行 I/O，避免阻塞其它线程更新状态）
            total_processed = len(self.checkpoint.completed_indices) + len(
                self.checkpoint.failed_indices
            )
            interval = self.config.get("checkpoint_interval", 10)
            need_save = total_processed % interval == 0

        if need_save:
            self.save_checkpoint()

    def mark_sample_failed(self, sample_index: int) -> None:
        """标记样本为失败"""
        need_save = False
        with self._checkpoint_lock:
            if sample_index not in self.checkpoint.failed_indices:
                self.checkpoint.failed_indices.append(sample_index)

            # 检查是否需要保存 checkpoint（在锁外执行 I/O，避免阻塞其它线程更新状态）
            total_processed = len(self.checkpoint.completed_indices) + len(
                self.checkpoint.failed_indices
            )
            interval = self.config.get("checkpoint_interval", 10)
            need_save = total_processed % interval == 0

        if need_save:
            self.save_checkpoint()

    def is_sample_processed(self, sample_index: int) -> bool:
        """检查样本是否已处理过"""
        return (
            sample_index in self.checkpoint.completed_indices
            or sample_index in self.checkpoint.failed_indices
        )

    def select_target_duration(self) -> int:
        """Select target duration from the defined ranges"""
        duration_ranges = self.config["duration_ranges"]
        target_range = random.choice(duration_ranges)
        max_duration = self.config.get(
            "max_duration_limit", 1800
        )  # Default to 30 minutes

        # Select a random duration within the chosen range
        target_duration = random.randint(
            target_range[0], min(target_range[1], max_duration)
        )
        return target_duration

    def build_candidate_pools(self) -> None:
        """
        从已加载的元数据构建候选池

        简化版本：直接遍历内存中的数据，无需流式处理
        """
        print(f"开始构建候选池，共 {len(self.finevideo_data)} 条记录...")

        # Initialize pools by duration categories
        self.short_videos = []  # < 300 seconds
        self.medium_videos = []  # 300-600 seconds
        self.long_videos = []  # > 600 seconds

        # Track processed video IDs to avoid duplicates
        processed_ids = set()
        skipped_no_qa = 0
        skipped_no_video = 0
        skipped_duplicate = 0

        for idx, video_data in enumerate(self.finevideo_data):
            if idx % 5000 == 0 and idx > 0:
                print(f"已处理 {idx}/{len(self.finevideo_data)} 条记录...")

            # 获取 video_id
            video_id = video_data.get("original_json_filename", "").replace(".json", "")
            if not video_id:
                # 尝试从 _video_filename 获取
                video_filename = video_data.get("_video_filename", "")
                if video_filename:
                    video_id = video_filename.replace(".mp4", "")
                else:
                    continue

            # 跳过重复
            if video_id in processed_ids:
                skipped_duplicate += 1
                continue

            # 检查是否有 Q&A
            q_and_a = video_data.get("content_metadata", {}).get("qAndA", [])
            if not q_and_a:
                skipped_no_qa += 1
                continue

            # 获取视频时长
            video_duration = video_data.get("duration_seconds", 0)
            if video_duration <= 0:
                continue

            # 检查视频文件是否存在
            video_filename = video_data.get("_video_filename", f"{video_id}.mp4")
            video_path = os.path.join(self.source_videos_dir, video_filename)

            if not os.path.exists(video_path):
                skipped_no_video += 1
                continue

            processed_ids.add(video_id)

            # Create candidate entry
            candidate = {
                "video_id": video_id,
                "video_name": video_data.get("original_video_filename", ""),
                "duration": video_duration,
                "video_data": video_data,
                "q_and_a": q_and_a,
                "sample_index": idx,
                "video_path": video_path,  # 直接使用源视频路径
            }

            # Add to appropriate pool based on duration
            if video_duration < 300:
                self.short_videos.append(candidate)
            elif video_duration <= 600:
                self.medium_videos.append(candidate)
            else:
                self.long_videos.append(candidate)

        # Shuffle pools for randomness
        random.shuffle(self.short_videos)
        random.shuffle(self.medium_videos)
        random.shuffle(self.long_videos)

        total_candidates = (
            len(self.short_videos) + len(self.medium_videos) + len(self.long_videos)
        )
        print("\n=== 候选池构建完成 ===")
        print(f"总候选数: {total_candidates}")
        print(f"  短视频 (<5min): {len(self.short_videos)}")
        print(f"  中等视频 (5-10min): {len(self.medium_videos)}")
        print(f"  长视频 (>10min): {len(self.long_videos)}")
        print("\n跳过统计:")
        print(f"  无 Q&A: {skipped_no_qa}")
        print(f"  视频文件不存在: {skipped_no_video}")
        print(f"  重复: {skipped_duplicate}")

    def select_video_segments(self, target_duration: int) -> List[VideoSegment]:
        """Select video segments to reach target duration using candidate pools"""
        segments = []
        current_duration = 0
        used_in_this_video = set()

        # Determine which pools to use based on target duration
        if target_duration <= 600:  # 5-10 minutes
            preferred_pools = [self.medium_videos, self.short_videos]
        elif target_duration <= 1200:  # 10-20 minutes
            preferred_pools = [self.medium_videos, self.long_videos, self.short_videos]
        else:  # 20-30 minutes
            preferred_pools = [self.long_videos, self.medium_videos, self.short_videos]

        # Create a combined pool with available videos
        available_candidates = []
        for pool in preferred_pools:
            for candidate in pool:
                if (
                    candidate["video_id"] not in self.used_video_ids
                    and candidate["video_id"] not in used_in_this_video
                ):
                    available_candidates.append(candidate)

        # Sort candidates by duration (prefer medium duration for better fit)
        available_candidates.sort(
            key=lambda x: abs(x["duration"] - target_duration / 3)
        )

        videos_with_questions = 0
        videos_too_long = 0

        # Select videos using greedy approach
        for candidate in available_candidates:
            if current_duration >= target_duration:
                break

            video_duration = candidate["duration"]

            # Check if adding this video exceeds target duration too much
            if current_duration + video_duration > target_duration * 1.2:
                videos_too_long += 1
                continue

            # Select questions from this video
            q_and_a = candidate["q_and_a"]
            videos_with_questions += 1

            num_questions = min(
                len(q_and_a),
                random.randint(
                    self.config["min_questions_per_segment"],
                    self.config["max_questions_per_segment"],
                ),
            )

            selected_questions = random.sample(q_and_a, num_questions)
            video_data = candidate["video_data"]

            # Create video segment
            segment = VideoSegment(
                video_name=video_data.get("original_video_filename", ""),
                video_id=candidate["video_id"],
                start_time=current_duration,
                end_time=current_duration + video_duration,
                duration=video_duration,
                metadata={
                    # Basic metadata
                    "content_fine_category": video_data.get(
                        "content_fine_category", ""
                    ),
                    "content_parent_category": video_data.get(
                        "content_parent_category", ""
                    ),
                    "duration_seconds": video_duration,
                    "original_json_filename": video_data.get(
                        "original_json_filename", ""
                    ),
                    "original_video_filename": video_data.get(
                        "original_video_filename", ""
                    ),
                    "resolution": video_data.get("resolution", ""),
                    "description": video_data.get("content_metadata", {}).get(
                        "description", ""
                    ),
                    "fps": video_data.get("content_metadata", {}).get("fps", ""),
                    "title": video_data.get("content_metadata", {}).get("title", ""),
                    # YouTube metadata - only keep categories
                    "youtube_categories": video_data.get("youtube_categories", []),
                },
                selected_questions=selected_questions,
            )

            segments.append(segment)
            current_duration += video_duration
            used_in_this_video.add(candidate["video_id"])

        print(
            f"Videos with questions: {videos_with_questions}, Videos too long: {videos_too_long}"
        )
        print(f"Selected {len(segments)} segments, total duration: {current_duration}s")

        # Mark all used videos as globally used
        for segment in segments:
            self.used_video_ids.add(segment.video_id)

        return segments

    def generate_reasoning_prompt(
        self, question: str, target_segment: VideoSegment, total_segments: int
    ) -> str:
        """Generate reasoning prompt for localization and answering"""
        localization_prompts = self.config.get(
            "localization_prompts",
            [
                "The video contains multiple unrelated segments. Please identify which segment contains the answer to the question.",
                "This is a compilation video with different scenes. Focus on the relevant segment for the question.",
                "Multiple video clips are combined. Locate the correct segment before answering.",
                "The video consists of several distinct parts. Find the part that answers the question.",
            ],
        )

        # 提供了四种定位的 prompt
        # 使用random.choice 随机选择一个模板，增加prompt的多样性
        localization_prompt = random.choice(localization_prompts)

        # 通过简单的布尔逻辑确定片段索引
        # 如果开始时间大于0，则为True（转换为1），否则为False（转换为0）
        # 简化的索引计算方法
        segment_idx = (
            target_segment.start_time > 0
        )  # Simple logic to determine segment index

        prompt = f"""{localization_prompt}

Video Segment Information:
- The video contains {total_segments} segments
- Segment {segment_idx + 1} (time {target_segment.start_time:.1f}s - {target_segment.end_time:.1f}s) contains the relevant content
- This segment is from: {target_segment.metadata.get("title", "Unknown")}

Question: {question}

Please:
1. Identify which segment contains the answer
2. Analyze the content in that segment
3. Provide the answer to the question"""

        return prompt

    def create_long_video_sample(self) -> LongVideoSample:
        """Create a single long video sample"""
        # 最大重试次数为5
        max_retries = 5
        for attempt in range(max_retries):
            try:
                # Select target duration
                target_duration = self.select_target_duration()
                print(f"Attempt {attempt + 1}: Target duration: {target_duration}s")

                # Select video segments
                segments = self.select_video_segments(target_duration)
                print(f"Selected {len(segments)} segments")

                if len(segments) < 2:
                    print(f"Not enough segments ({len(segments)}), retrying...")
                    continue

                # Collect all questions from all segments
                all_questions = []
                reasoning_prompts = []

                for segment in segments:
                    for q_data in segment.selected_questions:
                        question_info = {
                            "question": q_data["question"],
                            "answer": q_data["answer"],
                            "source_segment_idx": segments.index(segment),
                        }
                        all_questions.append(question_info)

                        # Generate reasoning prompt for this question
                        prompt = self.generate_reasoning_prompt(
                            q_data["question"], segment, len(segments)
                        )
                        reasoning_prompts.append(prompt)

                # Calculate total duration
                # 计算所有片段的总时长
                total_duration = sum(seg.duration for seg in segments)
                print(
                    f"Created sample with {len(all_questions)} questions, total duration: {total_duration}s"
                )

                # Verify total duration doesn't exceed the maximum limit
                if total_duration > self.config.get("max_duration_limit", 1800):
                    print(
                        f"Warning: Total duration {total_duration}s exceeds maximum limit of {self.config.get('max_duration_limit', 1800)}s"
                    )

                return LongVideoSample(
                    segments=segments,
                    questions=all_questions,
                    total_duration=total_duration,
                    reasoning_prompts=reasoning_prompts,
                )
            except Exception as e:
                print(f"Error in attempt {attempt + 1}: {e}")
                if attempt == max_retries - 1:
                    raise

        raise Exception("Failed to create long video sample after multiple attempts")

    def generate_dataset(self) -> List[Dict[str, Any]]:
        """Generate the complete long video reasoning dataset"""
        print(
            f"Generating {self.config['total_samples']} long video reasoning samples..."
        )

        dataset = []
        attempts = 0
        max_attempts = self.config["total_samples"] * 3

        while len(dataset) < self.config["total_samples"] and attempts < max_attempts:
            try:
                sample = self.create_long_video_sample()

                # Convert to dictionary format
                sample_dict = {
                    "id": len(dataset) + 1,
                    "segments": [
                        {
                            "video_name": seg.video_name,
                            "video_id": seg.video_id,
                            "start_time": seg.start_time,
                            "end_time": seg.end_time,
                            "duration": seg.duration,
                            "metadata": seg.metadata,
                        }
                        for seg in sample.segments
                    ],
                    "questions": sample.questions,
                    "reasoning_prompts": sample.reasoning_prompts,
                    "total_duration": sample.total_duration,
                    "num_segments": len(sample.segments),
                    "num_questions": len(sample.questions),
                }

                dataset.append(sample_dict)

                if len(dataset) % 10 == 0:
                    print(f"Generated {len(dataset)} samples...")

            except Exception as e:
                print(f"Error generating sample: {e}")

            attempts += 1

        print(f"Successfully generated {len(dataset)} samples")
        return dataset

    def get_video_path(self, video_id: str) -> str | None:
        """
        获取视频文件路径

        优先级：
        1. 从候选池中查找（包含完整路径信息）
        2. 从源视频目录查找
        3. 从临时目录查找（标准化后的视频）
        """
        # 首先从候选池中查找
        for pool in [self.short_videos, self.medium_videos, self.long_videos]:
            for candidate in pool:
                if candidate["video_id"] == video_id and candidate.get("video_path"):
                    if os.path.exists(candidate["video_path"]):
                        return candidate["video_path"]

        # 从源视频目录查找
        if self.source_videos_dir:
            source_video_path = os.path.join(self.source_videos_dir, f"{video_id}.mp4")
            if os.path.exists(source_video_path):
                return source_video_path

        # 从临时目录查找（可能是标准化后的视频）
        temp_video_path = os.path.join(self.temp_video_dir, f"{video_id}.mp4")
        if os.path.exists(temp_video_path):
            return temp_video_path

        print(f"Error: Video file not found for {video_id}")
        return None

    def merge_videos(
        self, segments: List[VideoSegment], output_filename: str
    ) -> str | None:
        """
        Merge multiple video segments into one long video

        改进：
        1. 先检查视频兼容性
        2. 如果不兼容或配置要求，先标准化视频
        3. 使用更安全的合并方式
        4. 合并后验证音画同步
        """
        # Ensure output directory exists
        os.makedirs(self.videos_dir, exist_ok=True)

        output_path = os.path.join(self.videos_dir, output_filename)
        temp_files = []
        temp_list_path = None

        try:
            print("\n=== Video Merge Diagnosis ===")

            # Step 1: 收集所有视频路径
            video_paths = []
            for i, segment in enumerate(segments):
                video_path = self.get_video_path(segment.video_id)
                if video_path and os.path.exists(video_path):
                    video_paths.append(video_path)
                else:
                    print(f"Warning: Video file not found for {segment.video_id}")

            if not video_paths:
                print("No valid video files found for merging")
                return None

            # Step 2: 检查视频兼容性
            compatible, issues = self.check_videos_compatibility(video_paths)

            if issues:
                print("\n⚠️  检测到视频兼容性问题:")
                for issue in issues[:5]:  # 只显示前5个问题
                    print(f"  - {issue}")
                if len(issues) > 5:
                    print(f"  ... 还有 {len(issues) - 5} 个问题")

            # Step 3: 决定是否需要标准化
            use_reencode = self.config.get("use_reencode_merge", True)
            normalize = self.config.get("normalize_videos", True)

            if not compatible or normalize:
                print("\n开始视频标准化处理...")
                normalized_map = self.normalize_videos_batch(video_paths)

                # 更新视频路径为标准化后的路径
                normalized_paths = []
                for original_path in video_paths:
                    if original_path in normalized_map:
                        normalized_paths.append(normalized_map[original_path])
                    else:
                        print(
                            f"⚠️  跳过未能标准化的视频: {os.path.basename(original_path)}"
                        )

                if len(normalized_paths) < 2:
                    print("标准化后的有效视频不足2个，无法合并")
                    return None

                video_paths = normalized_paths
                print(f"✓ 标准化完成，共 {len(video_paths)} 个视频")

            # Step 4: 创建视频列表文件
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".txt", delete=False
            ) as temp_file:
                temp_list_path = temp_file.name

                total_expected_duration = 0
                total_actual_duration = 0

                for i, (segment, video_path) in enumerate(zip(segments, video_paths)):
                    temp_files.append(video_path)
                    temp_file.write(f"file '{video_path}'\n")

                    # Get actual duration
                    actual_segment_duration = self.get_actual_video_duration(video_path)
                    expected_segment_duration = segment.duration

                    print(f"Segment {i + 1}: {segment.video_id}")
                    print(f"  Duration: {actual_segment_duration:.2f}s")

                    total_expected_duration += expected_segment_duration
                    total_actual_duration += actual_segment_duration

                print(f"\nTotal expected duration: {total_expected_duration:.2f}s")
                print(f"Total actual duration from files: {total_actual_duration:.2f}s")

            # Step 5: 选择合并策略
            if use_reencode:
                # 使用 filter_complex 重新编码合并（更安全，解决音画不同步）
                cmd = self._build_reencode_merge_cmd(video_paths, output_path)
            else:
                # 使用 concat demuxer 直接复制（快但可能有问题）
                cmd = [
                    "ffmpeg",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    temp_list_path,
                    "-c",
                    "copy",
                    "-y",
                    output_path,
                ]

            print(
                f"\n使用{'重新编码' if use_reencode else '流复制'}模式合并 {len(temp_files)} 个视频..."
            )
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)

            if result.returncode != 0:
                print(f"Error merging videos: {result.stderr}")
                return None

            # Step 6: 验证合并结果
            actual_merged_duration = self.get_actual_video_duration(output_path)
            print(f"✓ Successfully created video: {output_filename}")
            print(f"Merged duration: {actual_merged_duration:.2f}s")

            # Step 7: 检查音画同步
            is_synced, sync_diff = self.check_av_sync(output_path)
            if not is_synced:
                print(f"⚠️  检测到音画不同步: {sync_diff:.3f}s")

                # 如果还没有重新编码，尝试重新编码修复
                if not use_reencode:
                    print("尝试使用重新编码方式修复...")
                    os.remove(output_path)
                    cmd = self._build_reencode_merge_cmd(video_paths, output_path)
                    result = subprocess.run(
                        cmd, capture_output=True, text=True, timeout=3600
                    )

                    if result.returncode == 0:
                        is_synced, sync_diff = self.check_av_sync(output_path)
                        if is_synced:
                            print("✓ 重新编码后音画同步正常")
                        else:
                            print(f"✗ 重新编码后仍不同步: {sync_diff:.3f}s")
            else:
                print(f"✓ 音画同步检查通过 (差异: {sync_diff:.3f}s)")

            # Duration analysis
            expected_duration = sum(seg.duration for seg in segments)
            duration_diff = abs(actual_merged_duration - expected_duration)
            duration_diff_percent = (
                (duration_diff / expected_duration * 100)
                if expected_duration > 0
                else 100
            )

            print("Duration analysis:")
            print(f"  Expected: {expected_duration:.2f}s")
            print(f"  Actual: {actual_merged_duration:.2f}s")
            print(f"  Difference: {duration_diff:.2f}s ({duration_diff_percent:.1f}%)")

            return output_path

        except subprocess.TimeoutExpired:
            print("视频合并超时")
            return None
        except Exception as e:
            print(f"视频合并错误: {e}")
            return None
        finally:
            # Clean up temp list file
            if temp_list_path and os.path.exists(temp_list_path):
                os.unlink(temp_list_path)

    def _build_reencode_merge_cmd(
        self, video_paths: List[str], output_path: str
    ) -> List[str]:
        """
        构建使用 filter_complex 重新编码合并的 ffmpeg 命令
        这种方式可以确保音画同步
        """
        config = self.config

        cmd = ["ffmpeg", "-y"]

        # 添加所有输入文件
        for path in video_paths:
            cmd.extend(["-i", path])

        # 构建 filter_complex
        n = len(video_paths)

        # 视频和音频 filter
        video_filters = []
        audio_filters = []

        for i in range(n):
            # 标准化每个视频流
            video_filters.append(
                f"[{i}:v]scale={config.get('target_resolution', '1280x720')},"
                f"fps={config.get('target_fps', 30)},"
                f"setpts=PTS-STARTPTS[v{i}]"
            )
            # 标准化每个音频流
            audio_filters.append(
                f"[{i}:a]aresample={config.get('target_audio_sample_rate', 44100)},"
                f"aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"asetpts=PTS-STARTPTS[a{i}]"
            )

        # 构建 concat filter
        video_inputs = "".join([f"[v{i}]" for i in range(n)])
        audio_inputs = "".join([f"[a{i}]" for i in range(n)])

        filter_complex = (
            ";".join(video_filters)
            + ";"
            + ";".join(audio_filters)
            + ";"
            + f"{video_inputs}concat=n={n}:v=1:a=0[outv];"
            + f"{audio_inputs}concat=n={n}:v=0:a=1[outa]"
        )

        video_codec = config.get("target_video_codec", "libopenh264")

        cmd.extend(
            [
                "-filter_complex",
                filter_complex,
                "-map",
                "[outv]",
                "-map",
                "[outa]",
                "-c:v",
                video_codec,
                "-b:v",
                config.get("video_bitrate", "2M"),
                "-c:a",
                config.get("target_audio_codec", "aac"),
                "-b:a",
                config.get("audio_bitrate", "128k"),
            ]
        )

        # libx264 支持 preset 选项，libopenh264 不支持
        if video_codec == "libx264":
            cmd.extend(["-preset", "medium"])

        cmd.append(output_path)

        return cmd

    def process_and_save_sample(
        self, sample_dict: Dict[str, Any], sample_index: int, total_samples: int
    ) -> bool:
        """
        Process a single sample: merge videos and save to JSON

        线程安全版本，支持多线程并行处理
        """
        thread_id = threading.current_thread().name
        print(
            f"\n[{thread_id}][{sample_index + 1}/{total_samples}] Processing sample..."
        )

        # 检查是否已处理过（断点续传）
        if self.is_sample_processed(sample_index):
            print(
                f"[{thread_id}] Sample {sample_index + 1} already processed, skipping..."
            )
            return sample_index in self.checkpoint.completed_indices

        # Generate output filename
        video_filename = f"long_video_{sample_index + 1:04d}.mp4"
        output_video_path = os.path.join(self.videos_dir, video_filename)

        # 检查视频文件是否已存在（可能是之前部分完成的）
        if os.path.exists(output_video_path):
            print(f"[{thread_id}] Video file already exists: {video_filename}")
            # 验证视频是否有效
            actual_duration = self.get_actual_video_duration(output_video_path)
            if actual_duration > 0:
                print(
                    f"[{thread_id}] Existing video is valid, attempting to ensure JSON record exists..."
                )

                # 如果视频已存在但 JSON 记录缺失（如之前 JSON 写入失败），这里会补写
                expected_duration = sample_dict.get("total_duration", 0)
                duration_diff = abs(actual_duration - expected_duration)
                duration_diff_percent = (
                    (duration_diff / expected_duration) * 100
                    if expected_duration > 0
                    else 100
                )

                sample_copy = sample_dict.copy()
                sample_copy["merged_video_path"] = video_filename
                sample_copy["merged_video_full_path"] = output_video_path
                sample_copy["actual_duration"] = actual_duration
                sample_copy["duration_difference"] = duration_diff
                sample_copy["duration_difference_percent"] = duration_diff_percent

                json_max_retries = self.config.get("json_save_max_retries", 3)
                json_saved = False
                for attempt in range(json_max_retries + 1):
                    json_saved = self.save_single_sample_to_json(
                        sample_copy, sample_index, total_samples
                    )
                    if json_saved:
                        break
                    if attempt < json_max_retries:
                        time.sleep(self.config.get("retry_delay", 2))

                if not json_saved:
                    print(
                        f"[{thread_id}] ✗ Video exists but failed to write JSON after {json_max_retries + 1} attempts"
                    )
                    # 不标记 completed/failed，保持为未处理状态，便于下次运行重试写入
                    return False

                print(f"[{thread_id}] ✓ JSON record ensured, marking as completed")
                self._update_stats_on_success(sample_dict)
                self.mark_sample_completed(sample_index)
                return True

        # Extract segments from sample
        segments = []
        for seg_data in sample_dict["segments"]:
            # Recreate VideoSegment objects - note: selected_questions will be empty
            # since we moved questions to the top level
            segment = VideoSegment(
                video_name=seg_data["video_name"],
                video_id=seg_data["video_id"],
                start_time=seg_data["start_time"],
                end_time=seg_data["end_time"],
                duration=seg_data["duration"],
                metadata=seg_data["metadata"],
                selected_questions=[],  # Empty since questions are now at top level
            )
            segments.append(segment)

        # Merge videos with retry mechanism
        max_retries = self.config.get("video_process_max_retries", 3)
        retry_delay = self.config.get("retry_delay", 2)
        merged_video_path = None
        last_merge_error = None

        for attempt in range(max_retries + 1):  # +1 因为第一次不算重试
            if attempt > 0:
                print(
                    f"[{thread_id}] 重试视频合并 ({attempt}/{max_retries}): {video_filename}"
                )
                time.sleep(retry_delay)

                # 清理可能存在的不完整输出文件
                if os.path.exists(output_video_path):
                    try:
                        os.remove(output_video_path)
                        print(f"[{thread_id}] 已清理不完整的输出文件")
                    except Exception as e:
                        print(f"[{thread_id}] 清理文件失败: {e}")

            try:
                merged_video_path = self.merge_videos(segments, video_filename)
                if merged_video_path:
                    break  # 成功，退出重试循环
                else:
                    last_merge_error = "merge_videos 返回 None"
                    if attempt < max_retries:
                        print(f"[{thread_id}] 视频合并失败，准备重试...")
            except Exception as e:
                last_merge_error = str(e)
                if attempt < max_retries:
                    print(f"[{thread_id}] 视频合并异常 ({e})，准备重试...")

        if merged_video_path:
            # Get actual video duration using ffprobe
            actual_duration = self.get_actual_video_duration(merged_video_path)
            expected_duration = sample_dict["total_duration"]

            # Check if actual duration is within acceptable range
            max_duration_limit = self.config.get("max_duration_limit", 1800)
            duration_diff = abs(actual_duration - expected_duration)
            duration_diff_percent = (
                (duration_diff / expected_duration) * 100
                if expected_duration > 0
                else 100
            )

            print(
                f"[{thread_id}] Expected duration: {expected_duration:.2f}s, Actual duration: {actual_duration:.2f}s"
            )
            print(
                f"[{thread_id}] Duration difference: {duration_diff:.2f}s ({duration_diff_percent:.1f}%)"
            )

            # Check if video exceeds maximum duration limit
            if actual_duration > max_duration_limit:
                print(
                    f"[{thread_id}] ✗ Sample {sample_index + 1} rejected: Actual duration {actual_duration:.2f}s exceeds maximum limit of {max_duration_limit}s"
                )
                # Record rejected sample
                self.record_rejected_sample(
                    sample_dict,
                    sample_index,
                    actual_duration,
                    expected_duration,
                    duration_diff,
                    duration_diff_percent,
                    "Exceeds maximum duration limit",
                )
                # Remove the invalid video file
                try:
                    os.remove(merged_video_path)
                    print(
                        f"[{thread_id}] Removed invalid video file: {merged_video_path}"
                    )
                except Exception as e:
                    print(f"[{thread_id}] Error removing invalid video file: {e}")
                self.mark_sample_failed(sample_index)
                self._update_stats_on_failure()
                return False

            # Check if duration difference is too large (more than 10% difference)
            if duration_diff_percent > 10:
                print(
                    f"[{thread_id}] ✗ Sample {sample_index + 1} rejected: Duration difference {duration_diff_percent:.1f}% exceeds threshold of 10%"
                )
                # Record rejected sample
                self.record_rejected_sample(
                    sample_dict,
                    sample_index,
                    actual_duration,
                    expected_duration,
                    duration_diff,
                    duration_diff_percent,
                    "Duration difference exceeds threshold",
                )
                # Remove the invalid video file
                try:
                    os.remove(merged_video_path)
                    print(
                        f"[{thread_id}] Removed invalid video file: {merged_video_path}"
                    )
                except Exception as e:
                    print(f"[{thread_id}] Error removing invalid video file: {e}")
                self.mark_sample_failed(sample_index)
                self._update_stats_on_failure()
                return False

            # 检查音画同步
            is_synced, sync_diff = self.check_av_sync(merged_video_path)
            max_sync_diff = self.config.get("max_av_sync_diff", 0.1)
            if not is_synced:
                print(
                    f"[{thread_id}] ✗ Sample {sample_index + 1} rejected: Audio-video sync difference {sync_diff:.3f}s exceeds threshold of {max_sync_diff}s"
                )
                self.record_rejected_sample(
                    sample_dict,
                    sample_index,
                    actual_duration,
                    expected_duration,
                    duration_diff,
                    duration_diff_percent,
                    f"Audio-video sync issue: {sync_diff:.3f}s",
                )
                try:
                    os.remove(merged_video_path)
                    print(
                        f"[{thread_id}] Removed invalid video file: {merged_video_path}"
                    )
                except Exception as e:
                    print(f"[{thread_id}] Error removing invalid video file: {e}")
                self.mark_sample_failed(sample_index)
                self._update_stats_on_failure()
                return False

            # Update sample with video path
            sample_copy = sample_dict.copy()
            sample_copy["merged_video_path"] = video_filename
            sample_copy["merged_video_full_path"] = merged_video_path

            # Update sample with actual duration
            sample_copy["actual_duration"] = actual_duration
            sample_copy["duration_difference"] = duration_diff
            sample_copy["duration_difference_percent"] = duration_diff_percent

            # Save this sample to JSON file (线程安全) + retry
            json_max_retries = self.config.get("json_save_max_retries", 3)
            json_saved = False
            for attempt in range(json_max_retries + 1):
                json_saved = self.save_single_sample_to_json(
                    sample_copy, sample_index, total_samples
                )
                if json_saved:
                    break
                if attempt < json_max_retries:
                    time.sleep(self.config.get("retry_delay", 2))

            if not json_saved:
                print(
                    f"[{thread_id}] ✗ Failed to write JSON for sample {sample_index + 1} after {json_max_retries + 1} attempts"
                )
                # 不标记 completed/failed，保持为未处理状态，避免“视频存在但 JSON 缺失”被永久跳过
                return False

            # 更新统计和 checkpoint
            self._update_stats_on_success(sample_dict)
            self.mark_sample_completed(sample_index)

            print(f"[{thread_id}] ✓ Sample {sample_index + 1} completed and saved")
            return True
        else:
            print(
                f"[{thread_id}] ✗ Failed to merge video for sample {sample_index + 1} "
                f"after {max_retries + 1} attempts"
            )
            if last_merge_error:
                print(f"[{thread_id}]   Last error: {last_merge_error}")
            self.mark_sample_failed(sample_index)
            self._update_stats_on_failure()
            return False

    def _update_stats_on_success(self, sample_dict: Dict[str, Any]) -> None:
        """线程安全地更新成功统计"""
        with self._lock:
            self._stats["processed_count"] += 1
            self._stats["durations"].append(sample_dict["total_duration"])
            self._stats["segment_counts"].append(sample_dict["num_segments"])
            self._stats["question_counts"].append(sample_dict["num_questions"])

            for segment in sample_dict["segments"]:
                category = segment["metadata"].get("content_parent_category", "Unknown")
                self._stats["categories"][category] += 1

    def _update_stats_on_failure(self) -> None:
        """线程安全地更新失败统计"""
        with self._lock:
            self._stats["failed_count"] += 1

    def record_rejected_sample(
        self,
        sample_dict: Dict[str, Any],
        sample_index: int,
        actual_duration: float,
        expected_duration: float,
        duration_diff: float,
        duration_diff_percent: float,
        rejection_reason: str,
    ) -> None:
        """
        Record information about rejected samples for analysis

        线程安全版本
        """
        rejected_sample = {
            "sample_index": sample_index + 1,
            "rejection_reason": rejection_reason,
            "expected_duration": expected_duration,
            "actual_duration": actual_duration,
            "duration_difference": duration_diff,
            "duration_difference_percent": duration_diff_percent,
            "num_segments": sample_dict.get("num_segments", 0),
            "segment_durations": [
                seg["duration"] for seg in sample_dict.get("segments", [])
            ],
            "total_calculated_duration": sum(
                seg["duration"] for seg in sample_dict.get("segments", [])
            ),
        }

        with self._lock:
            self.rejected_samples.append(rejected_sample)
            self._stats["rejected_count"] += 1

            # Save rejected samples to file periodically
            if len(self.rejected_samples) % 10 == 1:
                self.save_rejected_samples()

    def save_rejected_samples(self) -> None:
        """Save rejected samples to JSON file"""
        try:
            with open(self.rejected_samples_file, "w", encoding="utf-8") as f:
                json.dump(self.rejected_samples, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"Error saving rejected samples: {e}")

    def save_single_sample_to_json(
        self, sample_dict: Dict[str, Any], sample_index: int, total_samples: int
    ) -> bool:
        """
        Save a single sample to JSON file

        线程安全版本，使用锁确保并发写入安全
        """
        with self._json_lock:
            try:
                # Create output directories if they don't exist
                os.makedirs(self.output_dir, exist_ok=True)
                os.makedirs(self.videos_dir, exist_ok=True)

                # Check if file exists and has content
                if (
                    os.path.exists(self.output_file)
                    and os.path.getsize(self.output_file) > 0
                ):
                    # Read existing data
                    with open(self.output_file, "r", encoding="utf-8") as f:
                        dataset = json.load(f)

                    # 检查是否已存在相同 ID 的样本（避免重复）
                    existing_ids = {s.get("id") for s in dataset}
                    if sample_dict.get("id") in existing_ids:
                        print(
                            f"Sample {sample_index + 1} already exists in JSON, skipping..."
                        )
                        return True

                    # Append new sample
                    dataset.append(sample_dict)
                else:
                    # Initialize with first sample
                    dataset = [sample_dict]

                # Write back to file (先写临时文件再替换，确保原子性)
                temp_file = self.output_file + ".tmp"
                with open(temp_file, "w", encoding="utf-8") as f:
                    json.dump(dataset, f, ensure_ascii=False, indent=2)

                # 原子性替换
                os.replace(temp_file, self.output_file)
                return True
            except Exception as e:
                print(f"Error saving sample to JSON: {e}")
                return False

    def get_actual_video_duration(self, video_path: str) -> float:
        """Get the actual duration of a video file using ffprobe"""
        try:
            cmd = [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                video_path,
            ]

            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            duration = float(result.stdout.strip())
            return duration
        except Exception as e:
            print(f"Error getting video duration for {video_path}: {e}")
            return 0.0

    def get_video_info(self, video_path: str) -> Optional[Dict[str, Any]]:
        """获取视频的详细编码信息，用于兼容性检查"""
        if not os.path.exists(video_path):
            return None

        try:
            cmd = [
                "ffprobe",
                "-v",
                "error",
                "-show_format",
                "-show_streams",
                "-of",
                "json",
                video_path,
            ]

            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            probe_data = json.loads(result.stdout)

            info = {
                "path": video_path,
                "duration": 0,
                "video_codec": None,
                "audio_codec": None,
                "width": 0,
                "height": 0,
                "fps": 0,
                "video_bitrate": 0,
                "audio_sample_rate": 0,
                "audio_channels": 0,
                "has_video": False,
                "has_audio": False,
                "video_start_time": 0,
                "audio_start_time": 0,
            }

            # 获取格式信息
            if "format" in probe_data:
                info["duration"] = float(probe_data["format"].get("duration", 0))

            # 获取流信息
            for stream in probe_data.get("streams", []):
                if stream.get("codec_type") == "video":
                    info["has_video"] = True
                    info["video_codec"] = stream.get("codec_name", "")
                    info["width"] = stream.get("width", 0)
                    info["height"] = stream.get("height", 0)
                    info["video_start_time"] = float(stream.get("start_time", 0))

                    # 解析帧率
                    fps_str = stream.get("r_frame_rate", "0/1")
                    if "/" in fps_str:
                        num, den = fps_str.split("/")
                        info["fps"] = float(num) / float(den) if float(den) > 0 else 0
                    else:
                        info["fps"] = float(fps_str)

                    info["video_bitrate"] = int(stream.get("bit_rate", 0))

                elif stream.get("codec_type") == "audio":
                    info["has_audio"] = True
                    info["audio_codec"] = stream.get("codec_name", "")
                    info["audio_sample_rate"] = int(stream.get("sample_rate", 0))
                    info["audio_channels"] = stream.get("channels", 0)
                    info["audio_start_time"] = float(stream.get("start_time", 0))

            return info

        except Exception as e:
            print(f"Error getting video info for {video_path}: {e}")
            return None

    def check_videos_compatibility(
        self, video_paths: List[str]
    ) -> Tuple[bool, List[str]]:
        """
        检查多个视频是否兼容（可以直接用 -c copy 合并）
        返回: (是否兼容, 不兼容原因列表)
        """
        if len(video_paths) < 2:
            return True, []

        issues = []
        video_infos = []

        for path in video_paths:
            info = self.get_video_info(path)
            if info is None:
                issues.append(f"无法获取视频信息: {path}")
                continue
            video_infos.append(info)

        if len(video_infos) < 2:
            return False, issues

        # 以第一个视频为参考
        ref = video_infos[0]

        for i, info in enumerate(video_infos[1:], 2):
            # 检查视频编码
            if info["video_codec"] != ref["video_codec"]:
                issues.append(
                    f"视频{i}编码不一致: {info['video_codec']} vs {ref['video_codec']}"
                )

            # 检查分辨率
            if info["width"] != ref["width"] or info["height"] != ref["height"]:
                issues.append(
                    f"视频{i}分辨率不一致: {info['width']}x{info['height']} vs {ref['width']}x{ref['height']}"
                )

            # 检查帧率（允许5%误差）
            if abs(info["fps"] - ref["fps"]) / max(ref["fps"], 1) > 0.05:
                issues.append(
                    f"视频{i}帧率不一致: {info['fps']:.2f} vs {ref['fps']:.2f}"
                )

            # 检查音频编码
            if info["audio_codec"] != ref["audio_codec"]:
                issues.append(
                    f"视频{i}音频编码不一致: {info['audio_codec']} vs {ref['audio_codec']}"
                )

            # 检查音频采样率
            if info["audio_sample_rate"] != ref["audio_sample_rate"]:
                issues.append(
                    f"视频{i}音频采样率不一致: {info['audio_sample_rate']} vs {ref['audio_sample_rate']}"
                )

            # 检查音频声道
            if info["audio_channels"] != ref["audio_channels"]:
                issues.append(
                    f"视频{i}音频声道不一致: {info['audio_channels']} vs {ref['audio_channels']}"
                )

            # 检查音视频起始时间差异（可能导致不同步）
            av_sync_diff = abs(info["video_start_time"] - info["audio_start_time"])
            if av_sync_diff > self.config.get("max_av_sync_diff", 0.1):
                issues.append(f"视频{i}音画起始时间差异过大: {av_sync_diff:.3f}s")

        return len(issues) == 0, issues

    def normalize_video(self, input_path: str, output_path: str) -> bool:
        """
        标准化单个视频：统一编码参数，确保音画同步

        支持重试机制，由 normalize_max_retries 配置控制
        """
        config = self.config
        max_retries = config.get("normalize_max_retries", 2)
        retry_delay = config.get("retry_delay", 2)

        # 先获取视频信息（不重试，信息获取失败说明文件有问题）
        info = self.get_video_info(input_path)
        if info is None:
            print(f"无法获取视频信息: {input_path}")
            return False

        last_error = None

        for attempt in range(max_retries + 1):  # +1 因为第一次不算重试
            try:
                if attempt > 0:
                    print(
                        f"  重试标准化 ({attempt}/{max_retries}): {os.path.basename(input_path)}"
                    )
                    time.sleep(retry_delay)

                    # 清理可能存在的不完整输出文件
                    if os.path.exists(output_path):
                        try:
                            os.remove(output_path)
                        except Exception:
                            pass

                # 获取视频编码器
                video_codec = config.get("target_video_codec", "libopenh264")

                # 构建 ffmpeg 命令
                cmd = [
                    "ffmpeg",
                    "-y",
                    "-i",
                    input_path,
                    # 视频设置
                    "-c:v",
                    video_codec,
                    "-b:v",
                    config.get("video_bitrate", "2M"),
                    "-r",
                    str(config.get("target_fps", 30)),
                    "-s",
                    config.get("target_resolution", "640x360"),
                ]

                # libx264 支持 preset 选项，libopenh264 不支持
                if video_codec == "libx264":
                    cmd.extend(["-preset", "medium"])

                # 音频设置
                cmd.extend(
                    [
                        "-c:a",
                        config.get("target_audio_codec", "aac"),
                        "-b:a",
                        config.get("audio_bitrate", "128k"),
                        "-ar",
                        str(config.get("target_audio_sample_rate", 44100)),
                        "-ac",
                        str(config.get("target_audio_channels", 2)),
                        # 关键：确保音视频同步
                        "-async",
                        "1",  # 音频同步
                        "-vsync",
                        "cfr",  # 固定帧率
                        # 处理没有音频的情况
                        "-map",
                        "0:v:0",  # 映射第一个视频流
                    ]
                )

                # 如果有音频流，添加音频映射
                if info["has_audio"]:
                    cmd.extend(["-map", "0:a:0?"])  # 映射第一个音频流（如果存在）
                else:
                    # 生成静音音轨
                    cmd.extend(
                        [
                            "-f",
                            "lavfi",
                            "-i",
                            f"anullsrc=channel_layout=stereo:sample_rate={config.get('target_audio_sample_rate', 44100)}",
                            "-map",
                            "1:a",
                            "-shortest",
                        ]
                    )

                cmd.append(output_path)

                result = subprocess.run(
                    cmd, capture_output=True, text=True, timeout=600
                )

                if result.returncode == 0:
                    return True
                else:
                    last_error = (
                        f"ffmpeg 返回码 {result.returncode}: {result.stderr[:200]}"
                    )
                    if attempt < max_retries:
                        print(f"  标准化失败，准备重试: {last_error}")

            except subprocess.TimeoutExpired:
                last_error = "超时"
                if attempt < max_retries:
                    print(f"  标准化超时，准备重试: {input_path}")

            except Exception as e:
                last_error = str(e)
                if attempt < max_retries:
                    print(f"  标准化异常，准备重试: {e}")

        # 所有重试都失败
        print(f"视频标准化最终失败 {input_path}: {last_error}")
        return False

    def check_av_sync(self, video_path: str) -> Tuple[bool, float]:
        """
        检查视频的音画同步性
        返回: (是否同步, 同步差异秒数)
        """
        try:
            # 使用 ffprobe 获取音视频流的时间信息
            cmd = [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type,start_time,duration",
                "-of",
                "json",
                video_path,
            ]

            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            probe_data = json.loads(result.stdout)

            video_start = 0
            audio_start = 0
            video_duration = 0
            audio_duration = 0

            for stream in probe_data.get("streams", []):
                if stream.get("codec_type") == "video":
                    video_start = float(stream.get("start_time", 0))
                    video_duration = float(stream.get("duration", 0))
                elif stream.get("codec_type") == "audio":
                    audio_start = float(stream.get("start_time", 0))
                    audio_duration = float(stream.get("duration", 0))

            # 计算起始时间差异
            start_diff = abs(video_start - audio_start)

            # 计算时长差异
            duration_diff = abs(video_duration - audio_duration)

            # 综合评估同步性
            max_diff = max(start_diff, duration_diff)
            threshold = self.config.get("max_av_sync_diff", 0.1)

            return max_diff <= threshold, max_diff

        except Exception as e:
            print(f"检查音画同步失败 {video_path}: {e}")
            return False, float("inf")

    def normalize_videos_batch(self, video_paths: List[str]) -> Dict[str, str]:
        """
        批量标准化视频
        返回: {原始路径: 标准化后路径} 的映射
        """
        normalized_dir = os.path.join(self.temp_video_dir, "normalized")
        os.makedirs(normalized_dir, exist_ok=True)

        result_map = {}
        workers = self.config.get("normalize_workers", 4)

        def normalize_single(path: str) -> Tuple[str, Optional[str]]:
            basename = os.path.basename(path)
            output_path = os.path.join(normalized_dir, f"norm_{basename}")

            # 如果已经标准化过，直接返回
            if os.path.exists(output_path):
                return path, output_path

            if self.normalize_video(path, output_path):
                return path, output_path
            return path, None

        print(f"开始批量标准化 {len(video_paths)} 个视频...")

        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(normalize_single, p): p for p in video_paths}

            for future in as_completed(futures):
                original_path, normalized_path = future.result()
                if normalized_path:
                    result_map[original_path] = normalized_path
                    print(f"✓ 标准化完成: {os.path.basename(original_path)}")
                else:
                    print(f"✗ 标准化失败: {os.path.basename(original_path)}")

        return result_map

    def diagnose_video_file(self, video_path: str, video_id: str) -> Dict[str, Any]:
        """Diagnose a video file to identify potential issues"""
        diagnosis = {
            "video_id": video_id,
            "file_exists": os.path.exists(video_path),
            "file_size": 0,
            "format_duration": 0,
            "stream_duration": 0,
            "video_streams": 0,
            "audio_streams": 0,
            "container": "",
            "video_codec": "",
            "audio_codec": "",
            "frame_rate": "",
            "resolution": "",
            "bit_rate": "",
            "issues": [],
        }

        if not diagnosis["file_exists"]:
            diagnosis["issues"].append("File does not exist")
            return diagnosis

        try:
            # Get file size
            diagnosis["file_size"] = os.path.getsize(video_path)

            # Get detailed information using ffprobe
            cmd = [
                "ffprobe",
                "-v",
                "error",
                "-show_format",
                "-show_streams",
                "-of",
                "json",
                video_path,
            ]

            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            probe_data = json.loads(result.stdout)

            # Extract format information
            if "format" in probe_data:
                format_info = probe_data["format"]
                diagnosis["format_duration"] = float(format_info.get("duration", 0))
                diagnosis["container"] = format_info.get("format_name", "")
                diagnosis["bit_rate"] = format_info.get("bit_rate", "")

            # Extract stream information
            if "streams" in probe_data:
                for stream in probe_data["streams"]:
                    if stream.get("codec_type") == "video":
                        diagnosis["video_streams"] += 1
                        diagnosis["video_codec"] = stream.get("codec_name", "")
                        diagnosis["frame_rate"] = stream.get("r_frame_rate", "")
                        if "width" in stream and "height" in stream:
                            diagnosis["resolution"] = (
                                f"{stream['width']}x{stream['height']}"
                            )

                        # Get duration from video stream
                        if "duration" in stream:
                            diagnosis["stream_duration"] = float(stream["duration"])

                    elif stream.get("codec_type") == "audio":
                        diagnosis["audio_streams"] += 1
                        diagnosis["audio_codec"] = stream.get("codec_name", "")

            # Check for issues
            if diagnosis["video_streams"] == 0:
                diagnosis["issues"].append("No video streams found")

            if diagnosis["format_duration"] == 0:
                diagnosis["issues"].append("Invalid duration in format")

            if abs(diagnosis["format_duration"] - diagnosis["stream_duration"]) > 1.0:
                diagnosis["issues"].append(
                    f"Duration mismatch: format={diagnosis['format_duration']:.2f}s, stream={diagnosis['stream_duration']:.2f}s"
                )

            if diagnosis["file_size"] == 0:
                diagnosis["issues"].append("Empty file")

        except Exception as e:
            diagnosis["issues"].append(f"Error probing file: {str(e)}")

        return diagnosis

    def save_dataset(self, dataset: List[Dict[str, Any]]) -> None:
        """
        Save the generated dataset to file and create merged videos

        支持多线程并行处理和断点续传
        """
        num_workers = self.config.get("num_workers", 4)
        total_samples = len(dataset)

        print(f"\n=== 开始处理 {total_samples} 个样本 ===")
        print(f"并行线程数: {num_workers}")
        print(f"Checkpoint 保存间隔: {self.config.get('checkpoint_interval', 10)}")

        # 计算需要处理的样本
        pending_indices = []
        skipped_count = 0
        for i in range(total_samples):
            if self.is_sample_processed(i):
                skipped_count += 1
            else:
                pending_indices.append(i)

        if skipped_count > 0:
            print(f"跳过已处理的样本: {skipped_count} 个")

        print(f"待处理样本: {len(pending_indices)} 个")

        if not pending_indices:
            print("所有样本已处理完成！")
            self._print_final_report()
            return

        # 记录开始时间
        start_time = time.time()

        # 使用线程池并行处理
        if num_workers > 1:
            self._process_samples_parallel(dataset, pending_indices, num_workers)
        else:
            self._process_samples_sequential(dataset, pending_indices)

        # 记录结束时间
        elapsed_time = time.time() - start_time

        # 保存最终 checkpoint
        self.save_checkpoint(force=True)

        # Save any remaining rejected samples
        if self.rejected_samples:
            self.save_rejected_samples()

        # Final report
        self._print_final_report(elapsed_time)

    def _process_samples_sequential(
        self, dataset: List[Dict[str, Any]], pending_indices: List[int]
    ) -> None:
        """顺序处理样本"""
        total_samples = len(dataset)
        for i in pending_indices:
            self.process_and_save_sample(dataset[i], i, total_samples)

    def _process_samples_parallel(
        self,
        dataset: List[Dict[str, Any]],
        pending_indices: List[int],
        num_workers: int,
    ) -> None:
        """并行处理样本"""
        total_samples = len(dataset)

        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            # 提交所有任务
            futures = {
                executor.submit(
                    self.process_and_save_sample, dataset[i], i, total_samples
                ): i
                for i in pending_indices
            }

            # 等待任务完成并处理结果
            completed = 0
            for future in as_completed(futures):
                sample_index = futures[future]
                completed += 1

                try:
                    _ = future.result()
                    # 进度报告
                    if completed % 10 == 0 or completed == len(pending_indices):
                        progress = (completed / len(pending_indices)) * 100
                        print(
                            f"\n>>> 进度: {completed}/{len(pending_indices)} ({progress:.1f}%) "
                            f"成功: {self._stats['processed_count']} 失败: {self._stats['failed_count']}"
                        )
                except Exception as e:
                    print(f"Error processing sample {sample_index + 1}: {e}")
                    self.mark_sample_failed(sample_index)
                    self._update_stats_on_failure()

    def _print_final_report(self, elapsed_time: float = 0) -> None:
        """打印最终报告"""
        print(f"\n{'=' * 50}")
        print("=== 处理完成 ===")
        print(f"{'=' * 50}")

        processed = self._stats["processed_count"]
        failed = self._stats["failed_count"]

        print(f"成功处理: {processed} 个样本")
        print(f"处理失败: {failed} 个样本")

        if elapsed_time > 0:
            print(f"总耗时: {elapsed_time / 60:.1f} 分钟")
            if processed > 0:
                avg_time = elapsed_time / processed
                print(f"平均每个样本: {avg_time:.1f} 秒")

        print("\n输出文件:")
        print(f"  数据集: {self.output_file}")
        print(f"  视频目录: {self.videos_dir}")
        print(f"  Checkpoint: {self.checkpoint_file}")

        if self.rejected_samples:
            print(f"  拒绝样本: {self.rejected_samples_file}")

        # Print statistics
        if self._stats["durations"]:
            self.print_statistics_from_data(
                self._stats["durations"],
                self._stats["segment_counts"],
                self._stats["question_counts"],
                dict(self._stats["categories"]),
            )

        # Print rejection statistics
        if self.rejected_samples:
            self.print_rejection_statistics()

    def print_statistics_from_data(
        self,
        durations: List[float],
        segment_counts: List[int],
        question_counts: List[int],
        categories: Dict[str, int],
    ) -> None:
        """Print dataset statistics from collected data"""
        print("\n=== Dataset Statistics ===")
        print(f"Total samples: {len(durations)}")

        # Duration distribution
        print(
            f"Duration - Min: {min(durations) / 60:.1f}min, Max: {max(durations) / 60:.1f}min, Avg: {sum(durations) / len(durations) / 60:.1f}min"
        )

        # Segment count distribution
        print(
            f"Segments per video - Min: {min(segment_counts)}, Max: {max(segment_counts)}, Avg: {sum(segment_counts) / len(segment_counts):.1f}"
        )

        # Question count distribution
        print(
            f"Questions per video - Min: {min(question_counts)}, Max: {max(question_counts)}, Avg: {sum(question_counts) / len(question_counts):.1f}"
        )

        # Category distribution
        print("Category distribution:")
        for category, count in sorted(categories.items()):
            print(f"  {category}: {count}")

        # Check for videos exceeding duration limit
        exceeded_count = sum(
            1 for d in durations if d > self.config.get("max_duration_limit", 1800)
        )
        if exceeded_count > 0:
            print(
                f"\nWarning: {exceeded_count} videos exceed the maximum duration limit of {self.config.get('max_duration_limit', 1800)} seconds ({self.config.get('max_duration_limit', 1800) / 60:.1f} minutes)"
            )

    def print_rejection_statistics(self) -> None:
        """Print statistics about rejected samples"""
        print("\n=== Rejection Statistics ===")
        print(f"Total rejected samples: {len(self.rejected_samples)}")

        if not self.rejected_samples:
            return

        # Group by rejection reason
        rejection_reasons = defaultdict(int)
        for sample in self.rejected_samples:
            rejection_reasons[sample["rejection_reason"]] += 1

        print("Rejection reasons:")
        for reason, count in sorted(rejection_reasons.items()):
            print(f"  {reason}: {count}")

        # Duration difference statistics
        duration_diffs = [
            s["duration_difference_percent"] for s in self.rejected_samples
        ]
        if duration_diffs:
            print(
                f"Duration difference - Min: {min(duration_diffs):.1f}%, Max: {max(duration_diffs):.1f}%, Avg: {sum(duration_diffs) / len(duration_diffs):.1f}%"
            )

        # Segment count statistics for rejected samples
        segment_counts = [s["num_segments"] for s in self.rejected_samples]
        if segment_counts:
            print(
                f"Segments in rejected samples - Min: {min(segment_counts)}, Max: {max(segment_counts)}, Avg: {sum(segment_counts) / len(segment_counts):.1f}"
            )

    def print_statistics(self, dataset: List[Dict[str, Any]]) -> None:
        """Print dataset statistics"""
        print("\n=== Dataset Statistics ===")
        print(f"Total samples: {len(dataset)}")

        if len(dataset) == 0:
            print("No samples generated.")
            return

        # Duration distribution
        durations = [sample["total_duration"] for sample in dataset]
        print(
            f"Duration - Min: {min(durations) / 60:.1f}min, Max: {max(durations) / 60:.1f}min, Avg: {sum(durations) / len(durations) / 60:.1f}min"
        )

        # Segment count distribution
        segment_counts = [sample["num_segments"] for sample in dataset]
        print(
            f"Segments per video - Min: {min(segment_counts)}, Max: {max(segment_counts)}, Avg: {sum(segment_counts) / len(segment_counts):.1f}"
        )

        # Question count distribution
        question_counts = [sample["num_questions"] for sample in dataset]
        print(
            f"Questions per video - Min: {min(question_counts)}, Max: {max(question_counts)}, Avg: {sum(question_counts) / len(question_counts):.1f}"
        )

        # Category distribution
        categories = defaultdict(int)
        for sample in dataset:
            for segment in sample["segments"]:
                categories[segment["metadata"]["content_parent_category"]] += 1

        print("Category distribution:")
        for category, count in sorted(categories.items()):
            print(f"  {category}: {count}")

    def cleanup_temp_videos(self) -> None:
        """
        清理临时视频目录

        注意：现在临时目录只包含标准化后的视频副本，
        源视频文件不会被删除
        """
        if os.path.exists(self.temp_video_dir):
            try:
                shutil.rmtree(self.temp_video_dir)
                print(f"已清理临时视频目录: {self.temp_video_dir}")
            except Exception as e:
                print(f"清理临时视频目录时出错: {e}")

    def run(self) -> None:
        """
        Run the complete generation process

        支持断点续传：
        - 如果存在 checkpoint，会从上次中断的地方继续
        - 已完成的样本会被跳过
        - 已使用的视频 ID 会被恢复
        """
        try:
            # Set random seed
            random.seed(self.config["random_seed"])

            # 尝试加载 checkpoint
            resume = self.config.get("resume", True)
            checkpoint_loaded = False
            if resume:
                checkpoint_loaded = self.load_checkpoint()

            # Load data
            self.load_finevideo_data()

            # 如果从 checkpoint 恢复，需要重新应用已使用的视频 ID
            if checkpoint_loaded:
                print(f"\n恢复已使用的视频 ID: {len(self.used_video_ids)} 个")

            # Generate dataset
            dataset = self.generate_dataset()

            # Save dataset (with parallel processing and checkpointing)
            self.save_dataset(dataset)

            # 处理完成后，可选择删除 checkpoint
            if len(self.checkpoint.completed_indices) >= self.config.get(
                "total_samples", 0
            ):
                print("\n所有样本处理完成，可以删除 checkpoint 文件")

        except KeyboardInterrupt:
            print("\n\n=== 用户中断 ===")
            print("正在保存 checkpoint...")
            self.save_checkpoint(force=True)
            if self.rejected_samples:
                self.save_rejected_samples()
            print(f"Checkpoint 已保存到: {self.checkpoint_file}")
            print("下次运行时将自动从断点恢复")

        except Exception as e:
            print("\n=== 发生错误 ===")
            print(f"错误信息: {e}")
            print("正在保存 checkpoint...")
            self.save_checkpoint(force=True)
            if self.rejected_samples:
                self.save_rejected_samples()
            print(f"Checkpoint 已保存到: {self.checkpoint_file}")
            raise

        finally:
            # Clean up temporary videos
            cleanup = self.config.get("cleanup_temp_on_finish", False)
            if cleanup:
                self.cleanup_temp_videos()
            else:
                print(f"\n临时视频目录保留: {self.temp_video_dir}")
                print("如需清理，请手动删除或设置 cleanup_temp_on_finish=True")


def main():
    """Main function"""
    # ========== 路径配置 ==========
    # 输出目录
    output_dir = "output/scale_finevideo_composition_dataset"

    # 已提取的 FineVideo 数据路径（由 extract_finevideo_samples.py 生成）
    # 元数据 JSON 文件
    source_metadata_file = "/path/to/finevideo_samples/metadata_filter_generated.json"
    # 视频文件目录
    source_videos_dir = "/path/to/finevideo_samples/videos"

    config = {
        "total_samples": 3000,
        "random_seed": 42,
        "min_questions_per_segment": 1,
        "max_questions_per_segment": 3,
        "duration_ranges": [
            (300, 600),  # 5 -10 min
            (600, 1200),  # 10-20 minutes
            # (1200, 1800),  # 20-30 minutes
        ],
        # ========== 数据源配置（必需） ==========
        # 已提取的元数据 JSON 文件路径
        "source_metadata_file": source_metadata_file,
        # 已提取的视频文件目录
        "source_videos_dir": source_videos_dir,
        # ========== 音画同步相关配置 ==========
        # 是否对视频进行预处理标准化（解决音画不同步的关键）
        "normalize_videos": True,
        # 合并时是否使用重新编码（True=更安全，False=更快但可能有问题）
        "use_reencode_merge": True,
        # 目标视频参数（标准化时使用）
        "target_resolution": "640x360",  # 360p
        "target_fps": 30,
        "target_video_codec": "libopenh264",  # 如果有 libx264 可改用 libx264
        "video_bitrate": "2M",
        # 目标音频参数
        "target_audio_codec": "aac",
        "target_audio_sample_rate": 44100,
        "target_audio_channels": 2,
        "audio_bitrate": "128k",
        # 最大允许的音画同步差异（秒），超过此值的视频将被拒绝
        "max_av_sync_diff": 0.1,
        # 标准化处理的并行线程数
        "normalize_workers": 4,
        # ========== 多线程和断点续传配置 ==========
        # 样本处理的并行线程数（视频合并是 CPU 密集型，建议 2-8）
        "num_workers": 8,
        # 每处理多少个样本保存一次 checkpoint
        "checkpoint_interval": 500,
        # 是否从 checkpoint 恢复（设为 False 则从头开始）
        "resume": True,
        # 处理完成后是否清理临时文件
        "cleanup_temp_on_finish": False,
        # ========== 重试机制配置 ==========
        # 视频合并处理最大重试次数（应对临时 I/O 问题）
        "video_process_max_retries": 3,
        # 视频标准化最大重试次数
        "normalize_max_retries": 3,
        # JSON 写入最大重试次数
        "json_save_max_retries": 3,
        # 重试间隔时间（秒）
        "retry_delay": 2,
    }

    # Create generator and run
    generator = FineVideoLongVideoGenerator(output_dir, config)
    generator.run()


if __name__ == "__main__":
    main()
