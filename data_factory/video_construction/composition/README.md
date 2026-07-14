# Multi-Segment Composition - Long Video Reasoning Dataset Generator

This tool generates a long-video reasoning dataset from the FineVideo dataset, creating questions that require temporal localization and reasoning by composing multiple short video clips into a long video.

## Data Processing Pipeline

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           Data Processing Pipeline                           │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────────────┐  │
│  │  FineVideo      │    │  Long Video      │    │  QA -> MCQ Converter     │  │
│  │  Raw Data       │───>│  Generator       │───>│  (qa_to_mcq_             │  │
│  │  (JSON)         │    │  (long_video_    │    │   converter_async.py)    │  │
│  │                 │    │   reasoning_     │    │                          │  │
│  │                 │    │   generator.py)  │    │                          │  │
│  └─────────────────┘    └─────────────────┘    └─────────────────────────┘  │
│         │                       │                        │                   │
│         v                       v                        v                   │
│  Short clips (5-30min)   Long video (3-4 clips)    MCQ questions (4-option)  │
│  + QA pairs              + Temporal localization    + Distractor generation  │
│                                                 questions                    │
│                                                                  │           │
│                                                                  v           │
│                                                           ┌────────────────┐ │
│                                                           │  Question       │ │
│                                                           │  Filter         │ │
│                                                           │  (mcq_text_     │ │
│                                                           │   inference_    │ │
│                                                           │   detector_     │ │
│                                                           │   async.py)     │ │
│                                                           └────────────────┘ │
│                                                                  │           │
│                                                                  v           │
│                                                           ┌────────────────┐ │
│                                                           │  Final Dataset  │ │
│                                                           │  (1548 samples  │ │
│                                                           │   7693 Qs)      │ │
│                                                           └────────────────┘ │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Core Component Details

### 1. Long Video Generator (`long_video_reasoning_generator.py`)

**Main Class**: `FineVideoLongVideoGenerator`

#### Generation Logic Flow

```
Load FineVideo metadata
        │
        v
┌─────────────────────────────────────────────────────────────────┐
│  1. Build candidate pool (classified by duration)                │
│     - short_videos: < 5min                                       │
│     - medium_videos: 5-10min                                     │
│     - long_videos: > 10min                                       │
└─────────────────────────────────────────────────────────────────┘
        │
        v
┌─────────────────────────────────────────────────────────────────┐
│  2. Generate samples in a loop (total_samples iterations)        │
│                                                                 │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │ 2.1 Select target duration range                         │    │
│  │     - (600, 1200): 10-20min                              │    │
│  │     - (1200, 1800): 20-30min                             │    │
│  └─────────────────────────────────────────────────────────┘    │
│         │                                                      │
│         v                                                      │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │ 2.2 Select video clips                                   │    │
│  │     - Randomly select 3-4 clips                          │    │
│  │     - Ensure content diversity (different categories)    │    │
│  │     - Track used video_ids (prevent duplicates)          │    │
│  └─────────────────────────────────────────────────────────┘    │
│         │                                                      │
│         v                                                      │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │ 2.3 Collect QA pairs                                     │    │
│  │     - Extract 1-3 QA pairs per clip                      │    │
│  │     - Ensure questions are relevant to clip content      │    │
│  └─────────────────────────────────────────────────────────┘    │
│         │                                                      │
│         v                                                      │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │ 2.4 Generate reasoning prompts                           │    │
│  │     - Describe each clip's content and time range        │    │
│  │     - Guide the model to locate the answer clip          │    │
│  └─────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────┘
        │
        v
┌─────────────────────────────────────────────────────────────────┐
│  3. Video Merge Processing                                       │
│                                                                 │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │ 3.1 Normalize videos (optional)                          │    │
│  │     - Resolution: 1280x720 or 640x360                    │    │
│  │     - FPS: 30fps                                         │    │
│  │     - Codec: libopenh264 / aac                           │    │
│  └─────────────────────────────────────────────────────────┘    │
│         │                                                      │
│         v                                                      │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │ 3.2 FFmpeg merge                                         │    │
│  │     - Fast mode: direct concat (possible A/V desync)     │    │
│  │     - Re-encode mode: filter_complex + normalize + merge │    │
│  └─────────────────────────────────────────────────────────┘    │
│         │                                                      │
│         v                                                      │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │ 3.3 Audio-video sync verification                        │    │
│  │     - Compare expected vs actual duration                │    │
│  │     - Reject sample if error > 0.1s                      │    │
│  └─────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────┘
        │
        v
┌─────────────────────────────────────────────────────────────────┐
│  4. Checkpoint/Resume and Fault Tolerance                        │
│                                                                 │
│  - Auto-save checkpoint every 500 samples                       │
│  - Multi-threaded parallel processing (4-8 threads)             │
│  - Retry mechanism: max 3 retries, 2s interval                  │
│  - Thread-safe checkpoint updates (using RLock)                 │
└─────────────────────────────────────────────────────────────────┘
```

#### Key Data Structures

```python
@dataclass
class VideoSegment:
    video_id: str              # YouTube video ID
    start_time: float          # Start time in the long video
    end_time: float            # End time
    duration: float            # Clip duration
    metadata: Dict             # Contains category, resolution, title, etc.

@dataclass
class LongVideoSample:
    id: int                    # Sample ID
    merged_video_path: str     # Merged video path
    total_duration: float      # Total duration (seconds)
    num_segments: int          # Number of clips (3-4)
    segments: List[VideoSegment]
    questions: List[Dict]      # Original QA pairs (to be converted)
    reasoning_prompts: List[str]
```

---

### 2. QA -> MCQ Converter (`qa_to_mcq_converter_async.py`)

**Main Class**: `AsyncQAToMCQConverter`

> **Important: not every question is converted to MCQ.**
> Each long video in the input dataset carries multiple open-ended QA pairs
> (typically 1-3 per segment). The converter processes a **subset** of these
> QA pairs, controlled by:
> - `--max_samples N` — only the first N samples in the dataset are processed
>   (default: all; use for debugging / smoke tests)
> - `--max_questions N` — only the first N questions per sample are converted
>   (default: all)
> - `--start_sample N` — skip the first N samples (for resume)
>
> The remaining open-ended QA pairs stay in the dataset unchanged and are
> available for downstream training as `problem_type=open_ended`. MCQ
> conversion is applied selectively because not every open-ended question
> is well-suited to MCQ form (e.g. questions with no clean "correct" option
> or where the answer is a long descriptive sentence).

#### Conversion Logic Flow

```
Input: Original QA pairs (question + answer) + video clip
        │
        v
┌─────────────────────────────────────────────────────────────────────────┐
│  1. Build System Prompt (Design Principles)                              │
│                                                                          │
│  1.1 Balanced option length (most important)                             │
│      - All option length differences < 15%                               │
│      - Correct answer must not be longest or shortest                    │
│      - All options use the same grammatical structure                    │
│                                                                          │
│  1.2 Distractor design principles                                        │
│      - Based on actual video content (no fabrication)                    │
│      - Plausible but excludable (requires audio-visual knowledge)        │
│      - Avoid common-sense errors (not obvious at a glance)               │
│                                                                          │
│  1.3 Anti-guessing strategies                                            │
│      - Avoid extreme words (always, never, all)                          │
│      - Random correct answer positions                                   │
│      - Balanced option detail level                                      │
│      - Must not be answerable by common sense/text alone                 │
└─────────────────────────────────────────────────────────────────────────┘
        │
        v
┌─────────────────────────────────────────────────────────────────────────┐
│  2. Batch Processing Strategy                                            │
│                                                                          │
│  ┌─────────────────────────────────────────────────────────────────┐    │
│  │ 2.1 Adaptive batch size                                         │    │
│  │     - Group questions from the same video (reduce API calls)     │    │
│  │     - Default batch size: 5 questions per batch                  │    │
│  │     - Concurrency: 5 (avoid rate limit)                          │    │
│  └─────────────────────────────────────────────────────────────────┘    │
│         │                                                             │
│         v                                                             │
│  ┌─────────────────────────────────────────────────────────────────┐    │
│  │ 2.2 Checkpoint/Resume mechanism                                 │    │
│  │     - Save checkpoint every 10 questions                        │    │
│  │     - Track: completed_tasks, failed_tasks, results              │    │
│  │     - Support: --retry-failed to retry failed tasks             │    │
│  └─────────────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────────┘
        │
        v
┌─────────────────────────────────────────────────────────────────────────┐
│  3. Gemini API Call                                                      │
│                                                                          │
│  Input format:                                                           │
│  ```                                                                     │
│  System: You are an MCQ design expert...                                 │
│                                                                          │
│  User: Please watch the video and convert the following QA to multiple   │
│        choice questions                                                  │
│                                                                          │
│  ## Q&A #0                                                              │
│  **Question:** Why does the player jump in this scene?                   │
│  **Answer:** To shoot a basket                                           │
│                                                                          │
│  ## Q&A #1                                                              │
│  ...                                                                     │
│                                                                          │
│  Design distractors based on video content; randomize correct answer     │
│  positions.                                                              │
│  ```                                                                     │
│                                                                          │
│  Output format (JSON):                                                   │
│  ```json                                                                 │
│  {                                                                       │
│    "results": [                                                          │
│      {                                                                   │
│        "question_idx": 0,                                                │
│        "mcq_question": "Rephrased question",                             │
│        "option_a": "Option A",                                           │
│        "option_b": "Option B",                                           │
│        "option_c": "Option C",                                           │
│        "option_d": "Option D",                                           │
│        "correct_answer": "A",                                            │
│        "explanation": "Explanation of why A is correct and others wrong" │
│      }                                                                   │
│    ]                                                                     │
│  }                                                                       │
│  ```                                                                     │
└─────────────────────────────────────────────────────────────────────────┘
        │
        v
┌─────────────────────────────────────────────────────────────────────────┐
│  4. Output Data Structure                                                │
│                                                                          │
│  {                                                                       │
│    "id": 1,                                                              │
│    "merged_video_path": "long_video_0001.mp4",                           │
│    "total_duration": 1248.1,                                             │
│    "num_segments": 3,                                                    │
│    "mcq_questions": [                                                    │
│      {                                                                   │
│        "segment_idx": 0,              // Index of source segment          │
│        "video_id": "4cvWcdmSLxs",     // Clip video ID                   │
│        "segment_start_time": 0,       // Clip position in long video     │
│        "segment_end_time": 497,                                           │
│        "original_question": "Original question",                          │
│        "original_answer": "Original answer",                              │
│        "mcq_question": "Multiple choice question",                        │
│        "option_a": "Option A",                                           │
│        "option_b": "Option B",                                           │
│        "option_c": "Option C",                                           │
│        "option_d": "Option D",                                           │
│        "correct_answer": "D",         // Correct answer (A/B/C/D)        │
│        "explanation": "Explanation"                                       │
│      }                                                                   │
│    ]                                                                     │
│  }                                                                       │
└─────────────────────────────────────────────────────────────────────────┘
```

---

### 3. Question Filter (`mcq_text_inference_detector_async.py`)

**Main Class**: `AsyncMCQTextInferenceDetector`

#### Filtering Logic Flow

```
Input: MCQ questions (question + 4 options + correct answer)
        │
        v
┌─────────────────────────────────────────────────────────────────────────┐
│  Detection target: Can the question be answered from text alone          │
│  (without watching the video)?                                           │
│                                                                          │
│  - deletable: Answer can be confidently inferred from text alone          │
│  - keep: Requires watching the video to determine the answer             │
│  - review: Borderline cases, needs manual review                         │
└─────────────────────────────────────────────────────────────────────────┘
        │
        v
┌─────────────────────────────────────────────────────────────────────────┐
│  Round 1 Test                                                            │
│                                                                          │
│  Analyze questions using DeepSeek Reasoner API                           │
│                                                                          │
│  Input: Question text + 4 options (no video)                             │
│                                                                          │
│  System Prompt requirements:                                             │
│  - Analyze whether the answer can be inferred from text alone            │
│  - Provide confidence (0-100)                                           │
│  - Identify reasoning type:                                              │
│    o option_length: Significant option length difference                │
│    o option_structure: Grammatical structure difference                 │
│    o common_sense: Inferred from common sense                           │
│    o option_content: Option itself is obviously right/wrong             │
│    o question_hint: The question contains a hint                         │
│    o elimination: Can be inferred by elimination                        │
│    o cannot_determine: Cannot determine                                  │
│                                                                          │
│  Output:                                                                 │
│  {                                                                       │
│    "can_infer": true/false,                                              │
│    "answer": "A/B/C/D/E",     // E = Cannot determine                    │
│    "confidence": 0-100,                                                 │
│    "reasoning_type": "...",                                              │
│    "reasoning": "Detailed reasoning process"                              │
│  }                                                                       │
└─────────────────────────────────────────────────────────────────────────┘
        │
        │
        ├──────────────────┬──────────────────┬──────────────────┐
        v                  v                  v                  v
   Model chooses E    Model wrong        Model low-conf       Model high-conf
   (cannot            (wrong answer)     correct (< 40)       correct (>= 70)
    determine)
        │                  │                  │                  │
        v                  v                  v                  v
    ┌─────────┐       ┌─────────┐       ┌─────────┐       ┌─────────────┐
    │  KEEP   │       │  KEEP   │       │  KEEP   │       │  Round 2     │
    │         │       │         │       │         │       │  verification│
    │         │       │         │       │         │       │  (shuffle    │
    │         │       │         │       │         │       │   options)   │
    └─────────┘       └─────────┘       └─────────┘       └─────────────┘
                                                           │
                                                           v
┌─────────────────────────────────────────────────────────────────────────┐
│  Round 2 Verification (only for high-confidence correct questions)       │
│                                                                          │
│  ┌─────────────────────────────────────────────────────────────────┐    │
│  │ 2.1 Shuffle option order                                        │    │
│  │     - Randomly reorder A/B/C/D                                   │    │
│  │     - Record old-to-new option mapping                           │    │
│  └─────────────────────────────────────────────────────────────────┘    │
│         │                                                             │
│         v                                                             │
│  ┌─────────────────────────────────────────────────────────────────┐    │
│  │ 2.2 Call API again with analysis                                 │    │
│  │     - Use shuffled option order                                  │    │
│  │     - If still correct with high confidence -> deletable         │    │
│  │     - If wrong or confidence drops -> review                     │    │
│  └─────────────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────────┘
        │
        v
┌─────────────────────────────────────────────────────────────────────────┐
│  Final Classification Rules                                              │
│                                                                          │
│  ┌───────────────────────────────────────────┬────────────────────────┐  │
│  │ Condition                                 │ Classification          │  │
│  ├───────────────────────────────────────────┼────────────────────────┤  │
│  │ Model chooses E (cannot determine)         │ KEEP                   │  │
│  │ Model gets wrong answer                    │ KEEP                   │  │
│  │ Low-confidence correct (< 40)              │ KEEP                   │  │
│  │ High-confidence correct + Round 2 pass     │ DELETABLE              │  │
│  │ High-confidence correct + Round 2 fail     │ REVIEW                 │  │
│  │ Medium-confidence correct (40-70)          │ REVIEW                 │  │
│  │ API call failure                           │ KEEP                   │  │
│  └───────────────────────────────────────────┴────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────┘
```

---

### 3.5 Text-Only MCQ Converter (`qa_to_mcq_text_converter_async.py`)

**Main Class**: `AsyncQAToMCQTextConverter`

A **text-only** variant of the QA → MCQ pipeline. It does **not** read or
encode the video; it builds MCQ prompts purely from the FineVideo metadata
record (`content_metadata.qAndA` and the scene annotations).

#### When to use it

- **Smoke tests** — verify FineVideo metadata is descriptive enough to
  generate plausible MCQs without paying the cost of video encoding
- **API quota-constrained runs** — DeepSeek text calls are cheap
- **Rapid iteration on prompts** — the text-only path is the fastest
  way to tune MCQ quality before running the full video-aware pipeline

#### Differences from the video-aware converter

| Aspect | `qa_to_mcq_converter_async.py` | `qa_to_mcq_text_converter_async.py` |
|---|---|---|
| Video input | Required (segment video files) | Not required (metadata only) |
| LLM backend | Gemini | DeepSeek (OpenAI-compatible) |
| Source of "ground truth" | Video + audio + ASR | FineVideo metadata fields only |
| Output schema | `mcq_dataset.json` (legacy) | `mcq_dataset.json` (legacy, same shape) |
| Downstream filter | `mcq_text_inference_detector_async.py` | Same detector (the output schema matches) |

Both converters feed the same `mcq_text_inference_detector_async.py`
filter, so a unified training set can mix MCQs from either path.

---

## Final Data Interface

### Output File Structure

```
output/finevideo_long_video_dataset/
├── 00_large.json                     # Training set first half (1257 samples)
├── 01_small.json                     # Training set second half (291 samples)
└── long_video_dataset_mcq_filtered.json  # Complete filtered dataset (1548 samples)
```

### Data Statistics

| Metric | Value |
|------|------|
| **Total Samples** | 1,548 |
| **Total Questions** | 7,693 |
| **Total Clips** | 4,990 |
| **Mean Questions/Sample** | 4.97 |

### Video Duration Distribution

| Duration Range | Sample Count | Proportion |
|----------|--------|------|
| 10-15 min | - | - |
| 15-20 min | - | - |
| 20-25 min | - | - |
| 25-30 min | - | - |
| **Mean Duration** | **1248.1s (20.8 min)** | - |

### Clip Count Distribution

| Clip Count | Sample Count | Proportion |
|--------|--------|------|
| 3 clips | 1,202 | 77.6% |
| 4 clips | 346 | 22.4% |

### Question Count Distribution

| Question Count | Sample Count | Proportion |
|--------|--------|------|
| 1-2 Qs | 85 | 5.5% |
| 3-4 Qs | 549 | 35.5% |
| 5-6 Qs | 625 | 40.4% |
| 7-10 Qs | 283 | 18.3% |
| 11 Qs | 3 | 0.2% |

### Content Category Distribution (Top 10)

| Parent Category | Clip Count | Proportion |
|--------|--------|------|
| Entertainment | 868 | 17.4% |
| Education | 834 | 16.7% |
| Lifestyle | 714 | 14.3% |
| Hobbies & Interests | 654 | 13.1% |
| Science & Technology | 510 | 10.2% |
| News & Politics | 478 | 9.6% |
| Art & Creativity | 431 | 8.6% |
| Sports | 319 | 6.4% |
| Automotive | 182 | 3.6% |
| Other | 190 | 3.8% |

### Final Data Format

```json
[
  {
    "id": 1,
    "merged_video_path": "long_video_0001.mp4",
    "total_duration": 1248.1,
    "num_segments": 3,
    "segments": [
      {
        "video_id": "4cvWcdmSLxs",
        "start_time": 0,
        "end_time": 497,
        "duration": 497,
        "metadata": {
          "content_fine_category": "Mental Health Tips",
          "content_parent_category": "Lifestyle",
          "resolution": "640x360",
          "fps": 25.0,
          "title": "Finding Ways to Unwind with Yashini Suppayah"
        }
      }
    ],
    "mcq_questions": [
      {
        "segment_idx": 0,
        "video_id": "4cvWcdmSLxs",
        "segment_start_time": 0,
        "segment_end_time": 497,
        "original_question": "Original question...",
        "original_answer": "Original answer...",
        "mcq_question": "According to Yashini, what quote does Caroline Richardson say about improving life?",
        "option_a": "Option A: Declutter items on your desk",
        "option_b": "Option B: Organize your home office",
        "option_c": "Option C: Consider donating some clothes",
        "option_d": "Option D: Clean out any single closet",
        "correct_answer": "D",
        "explanation": "Explanation..."
      }
    ]
  }
]
```

## Project Structure

```
video_construction/composition/
├── long_video_reasoning_generator.py     # Main generator: generate long video dataset
├── config.yaml                           # Configuration file
├── check_video_exist.py                  # Video existence checking tool
├── filter_used_segments.py               # Used segment filtering script
├── finevideo_metadata_example.json       # FineVideo metadata format example (see §Auxiliary Files)
├── findvideo_readme.md                   # FineVideo dataset description (see §Auxiliary Files)
├── qa_to_mcq/                            # QA -> MCQ conversion module
│   ├── qa_to_mcq_converter.py            # Sync converter: uses Gemini API
│   ├── qa_to_mcq_converter_async.py      # Async converter (recommended for batch)
│   ├── qa_to_mcq_text_converter_async.py # Text-only converter: uses DeepSeek, no video required
│   ├── mcq_text_inference_detector.py    # Sync detector: filter "guessable" MCQs
│   ├── mcq_text_inference_detector_async.py  # Async detector (recommended)
│   ├── filter_dataset_by_report.py       # Apply detector report to drop flagged MCQs
│   ├── test_mcq_conversion.py            # Integration test for converter
│   └── test_qa_to_mcq_text_converter_async.py  # Unit test for text-only converter
└── output/finevideo_long_video_dataset/  # Output data directory
```

## Auxiliary Files

Two files in the root of this directory document the FineVideo dataset
itself; they are not produced by the pipeline but consumed as input.

### `findvideo_readme.md`

A short, self-contained description of the [FineVideo dataset](https://huggingface.co/datasets/BAAI/FineVideo):
origin, total video count, annotation schema, and license. Read this
first if you are unfamiliar with FineVideo and need to understand what
`long_video_reasoning_generator.py` consumes.

### `finevideo_metadata_example.json`

A trimmed example of one FineVideo metadata record. The generator reads
records of this shape from the source `metadata.json` you point it at.
The top-level fields are:

| Field | Type | Description |
|---|---|---|
| `content_parent_category` | string | Coarse domain (e.g. "Education", "News & Politics") |
| `content_fine_category` | string | Fine-grained domain (e.g. "Engineering Projects") |
| `duration_seconds` | number | Source video length in seconds |
| `resolution` | string | e.g. "640x360" |
| `original_json_filename` | string | YouTube video id; source identifier |
| `original_video_filename` | string | YouTube video id; matching mp4 file |
| `text_to_speech` | string | Full ASR transcript (no timestamps) |
| `text_to_speech_word_count` | number | ASR word count |
| `timecoded_text_to_speech` | list | ASR segments, each with `start` / `end` / `text` |
| `content_metadata` | object | Rich per-video annotations: |
| `content_metadata.characterList` | list | Characters appearing in the video (id, name, description) |
| `content_metadata.description` | string | One-paragraph video summary |
| `content_metadata.fps` | number | Source video frame rate |
| `content_metadata.scenes` | list | Scene-level annotations (activities, cast, props, mood, narrative, audio-visual correlation, dynamism score) |
| `content_metadata.qAndA` | list | **Open-ended QA pairs originally written for the video** — these are the source of the long-video QA samples |
| `content_metadata.storylines` | object | Story-arc metadata (climax, scenes) |
| `content_metadata.trimmingSuggestions` | list | Suggested edit cuts |
| `content_metadata.title` | string | Source video title |
| `youtube_*` | various | YouTube-side metadata: title, description, tags, view count, channel, upload date |

The generator consumes `content_metadata.qAndA` (and the related scene
metadata) to assemble reasoning prompts. `content_metadata.scenes`,
`timecoded_text_to_speech`, and `characterList` are read for the
"describe the segment" step. Fields outside `content_metadata` are kept
on each output sample for downstream traceability.

## Usage

### 1. Prepare FineVideo Data

Ensure FineVideo dataset metadata and video files have been extracted.

### 2. Generate Long Video Dataset

The generator is invoked as a CLI script. Its `main()` reads configuration
from the module-level constants; the most direct way to customize a run is
to edit those values (or copy the file) before running:

```bash
python long_video_reasoning_generator.py
```

The underlying class is `FineVideoLongVideoGenerator`. To embed it in
another script:

```python
from long_video_reasoning_generator import FineVideoLongVideoGenerator

config = {
    "total_samples": 1000,
    "random_seed": 42,
    "source_metadata_file": "/path/to/metadata.json",
    "source_videos_dir": "/path/to/videos",
    "duration_ranges": [
        (600, 1200),  # 10-20 minutes
        (1200, 1800), # 20-30 minutes
    ],
    "num_workers": 4,
    "resume": True,
}

generator = FineVideoLongVideoGenerator(output_dir="output", config=config)
generator.run()
```

`source_metadata_file` should point to a JSON of records matching the
schema in `finevideo_metadata_example.json` (see §Auxiliary Files).

### 3. Convert to MCQ Format

```bash
export GEMINI_API_KEY=your_api_key
python qa_to_mcq/qa_to_mcq_converter_async.py \
  --dataset output/long_video_dataset.json \
  --video_dir output/temp_videos \
  --output output/mcq_dataset.json \
  --concurrency 5 \
  --batch_size 5
```

### 4. Filter Guessable Questions

```bash
export DEEPSEEK_API_KEY=your_api_key
python qa_to_mcq/mcq_text_inference_detector_async.py \
  --mcq_file output/mcq_dataset.json \
  --output output/inference_report.json \
  --concurrency 5 \
  --high_threshold 70 \
  --low_threshold 40
```

### 5. Generate Final Dataset

After filtering, delete questions marked as `deletable` to produce the final training data.

## Configuration Parameters

### Video Processing Parameters

```yaml
normalize_videos: true              # Whether to normalize videos
target_resolution: "1280x720"       # Target resolution
target_fps: 30                      # Target frame rate
use_reencode_merge: true            # Whether to re-encode when merging
max_av_sync_diff: 0.1               # Max A/V sync difference (seconds)
```

### Multi-threading Configuration

```yaml
num_workers: 4                      # Number of worker threads for sample processing
checkpoint_interval: 500            # Checkpoint save interval
resume: true                        # Whether to resume from checkpoint
```

## Data Construction Purpose

The long-video reasoning dataset created by this tool is used for:

1. **Temporal Localization Training**: Models must first locate the specific video clip containing the answer, then perform reasoning
2. **Multi-clip Understanding**: Train models to handle long videos containing multiple unrelated scenes
3. **Long-context Reasoning**: Improve the model's information retrieval and reasoning ability in long videos
4. **Robustness Testing**: Test model distraction resistance by mixing different types of video clips
5. **Multi-modal Understanding**: Combine visual, audio, and text information for comprehensive reasoning

## Dependencies

- Python 3.10+
- ffmpeg (video processing)
- ffprobe (video analysis)
- google-genai (MCQ conversion, requires Gemini API)
- openai (question filtering, requires DeepSeek API)
- Other dependencies: see `requirements.txt`

## License

This project is for research and educational purposes only.
