from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .reporting import render_text_report
from .suites import run_selected_suites


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Python verification harness for the archived MATLAB simulations.")
    parser.add_argument("--suite", choices=["core", "higher-spin", "nv", "all"], default="all")
    parser.add_argument("--mode", choices=["faithful", "reference", "both"], default="both")
    parser.add_argument("--json-out", type=Path, help="Optional path for machine-readable JSON output.")
    parser.add_argument("--indent", type=int, default=2, help="JSON indentation when --json-out is used.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    results = run_selected_suites(args.suite, args.mode)
    print(render_text_report(results))

    if args.json_out:
        args.json_out.write_text(json.dumps(_to_jsonable(results), indent=args.indent) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
