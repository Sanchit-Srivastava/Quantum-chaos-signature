#!/usr/bin/env python3
"""Regenerate figures from a saved result directory."""

from __future__ import annotations

import argparse

from src.publication.replot import plot_results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "result_dir", help="directory containing config.yaml and data.npz"
    )
    parser.add_argument(
        "--format",
        action="append",
        dest="formats",
        choices=("pdf", "png"),
        help="output format; repeat for both (defaults to config.yaml)",
    )
    args = parser.parse_args()
    for output in plot_results(args.result_dir, formats=args.formats):
        print(output)


if __name__ == "__main__":
    main()
