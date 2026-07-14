#!/usr/bin/env python3
"""
Purpose: Print context around a specified character offset in a text or JSON file.

Main logic:
- Read a window by character offset
- Tolerate locally invalid bytes via errors=replace
- Used to locate the char offset from a JSONDecodeError

Input:
- input_path: file to read
- --pos: center character offset
- --window: window size on each side

Output:
- stdout: context snippet
"""

import argparse


def read_slice(path: str, pos: int, window: int) -> str:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()

    start = max(0, pos - window)
    end = min(len(content), pos + window)
    return content[start:end]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Print context around a character offset."
    )
    parser.add_argument("input_path", help="File to inspect")
    parser.add_argument("--pos", type=int, required=True, help="Character offset")
    parser.add_argument("--window", type=int, default=300, help="Context window")
    args = parser.parse_args()

    print("==== CONTEXT START ====")
    print(read_slice(args.input_path, args.pos, args.window))
    print("==== CONTEXT END ====")


if __name__ == "__main__":
    main()
