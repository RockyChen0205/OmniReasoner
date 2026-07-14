"""
Purpose: Verify that open_r1 two-stage fast/slow defaults match the public OmniReasoner contract.

Main logic:
- Directly import open_r1.two_stage.constants
- Assert that key default values for fast/slow stage conform to the current contract

Input:
- None

Output:
- unittest assertion results
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from open_r1.two_stage import constants


class TestTwoStageFastConstantsContract(unittest.TestCase):
    def test_fast_stage_budget_defaults(self) -> None:
        expected = {
            "FAST_FRAME_TOKEN": 64,
            "FAST_MAX_FRAMES": 512,
            "FAST_VIDEO_MAX_PIXELS": 50176,
            "FAST_FPS": 1,
            "SLOW_FRAME_TOKEN": 128,
            "SLOW_MAX_FRAMES": 60,
            "SLOW_VIDEO_MAX_PIXELS": 100352,
            "SLOW_FPS": 2,
        }

        for key, value in expected.items():
            self.assertEqual(getattr(constants, key), value, key)


if __name__ == "__main__":
    unittest.main()
