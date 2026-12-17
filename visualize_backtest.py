"""Thin CLI entrypoint for static PNG and interactive HTML backtest tearsheets."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from rth_backtest.visualize import (
    generate_tearsheets,
    render_html_report,
    render_png_tearsheet,
)

__all__ = [
    "generate_tearsheets",
    "main",
    "parse_args",
    "render_html_report",
    "render_png_tearsheet",
]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for tearsheet generation."""
    parser = argparse.ArgumentParser(description="Generate PNG and HTML backtest tearsheets.")
    parser.add_argument("--out-dir", type=Path, default=Path("./outputs"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for generating PNG and HTML tearsheets."""
    args = parse_args(argv)
    png_path, html_path = generate_tearsheets(args.out_dir)
    print(f"Generated tearsheets: {png_path} and {html_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
