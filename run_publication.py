#!/usr/bin/env python3
"""Run one manuscript calculation from a YAML file."""

from __future__ import annotations

import argparse

from src.publication.runner import run_publication_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="YAML calculation file")
    parser.add_argument("--workers", type=int, help="override the YAML worker count")
    parser.add_argument("--output-dir", help="override the YAML result directory")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace existing result files in the output directory",
    )
    args = parser.parse_args()

    output = run_publication_config(
        args.config,
        output_dir=args.output_dir,
        workers=args.workers,
        overwrite=args.overwrite,
    )
    print(f"Results written to {output}")


if __name__ == "__main__":
    main()
