# Data Schemas

## SFT Message Schema

Cold-start SFT records are message trajectories. A sample can be 3 turns
for direct-answer mode or 5 turns for two-stage zoom mode.

```text
system
user      full video + task
assistant <think>...</think><answer>...</answer>
```

or:

```text
system
user      full video + task
assistant <think>...</think><interval>[start, end]</interval>
user      full video + zoom clip + task
assistant <think>...</think><answer>...</answer>
```

## Unified RL Schema

RL samples use `schema_version = "v1"` and store ground truth under `labels`.

```json
{
  "schema_version": "v1",
  "path": "video.mp4",
  "duration": 120.0,
  "problem": "Question text",
  "problem_type": "multiple_choice",
  "solution": "A",
  "data_type": "video",
  "labels": {
    "correct_answer": "A",
    "gt_intervals": [[10.0, 25.0]],
    "tgt": null,
    "anomaly": null
  },
  "zoomin_intervals": []
}
```

Canonical `problem_type` values:

- `multiple_choice`
- `open_ended`
- `anomaly_detection`

## Reward Output Format

Strict completion formats:

```xml
<think>...</think><answer>...</answer>
<think>...</think><interval>[start, end]</interval>
```

No extra text is allowed outside tags.
