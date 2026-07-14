#!/usr/bin/env python3
"""
Purpose: Format a JSON file and write it to the target path.

Main logic:
- Read a standard JSON file
- Re-serialize with the specified indent
- Write to stdout by default; can also overwrite the input file or write to a new file

Input:
- input_json: input JSON file
- --output: output JSON file
- --inplace: overwrite input file in place

Output:
- stdout or output_json: formatted JSON
"""

import argparse
import json
import sys


def format_json_file(input_path: str, indent: int) -> str:
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return json.dumps(data, indent=indent, ensure_ascii=False) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Format a JSON file.")
    parser.add_argument("input_json", help="Path to a standard JSON file")
    parser.add_argument("--output", default="", help="Write formatted JSON here")
    parser.add_argument("--inplace", action="store_true", help="Overwrite input_json")
    parser.add_argument("--indent", type=int, default=2, help="Indent size")
    args = parser.parse_args()

    formatted = format_json_file(args.input_json, args.indent)

    output_path = args.input_json if args.inplace else args.output
    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(formatted)
    else:
        sys.stdout.write(formatted)


if __name__ == "__main__":
    main()
