# Video Utils

`utils/video_utils.py` is the shared video helper module used by
`preprocess_*.py` and `verify_*.py`.

## Modules

```
utils/
├── video_utils.py              # ffprobe, ffmpeg, optional decord helpers
├── preprocess_*.py             # dataset preprocess workflows
└── verify_anomaly_dataset.py   # verification-only workflow
```

## Dependencies

- `ffprobe` and `ffmpeg` are required.
- `decord` is optional. If unavailable, frame-level checks are skipped.

## Example

```python
from utils.video_utils import (
    VideoInfo,
    get_video_info_ffprobe,
    verify_video_decord,
    verify_video_complete,
    create_speed_video_ffmpeg,
)

info = get_video_info_ffprobe("path/to/video.mp4")

is_valid, error = verify_video_complete("path/to/video.mp4")
```

For command-line workflows, use `utils/preprocess_*.py`,
`utils/verify_anomaly_dataset.py`, or `utils/video_track_detector.py`.
