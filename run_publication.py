#!/usr/bin/env python3
"""Run one manuscript calculation from a YAML file."""

from __future__ import annotations

import argparse
import json
import os


THREAD_LIMIT_VARIABLES = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
)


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
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="check the output target and storage estimate without calculating",
    )
    args = parser.parse_args()

    for name in THREAD_LIMIT_VARIABLES:
        os.environ[name] = "1"

    from src.publication.runner import (
        preflight_publication_config,
        run_publication_config,
    )

    if args.preflight_only:
        report = preflight_publication_config(
            args.config,
            output_dir=args.output_dir,
            workers=args.workers,
            overwrite=args.overwrite,
        )
        print(json.dumps(report, indent=2, sort_keys=True))
        return

    output = run_publication_config(
        args.config,
        output_dir=args.output_dir,
        workers=args.workers,
        overwrite=args.overwrite,
    )
    print(f"Results written to {output}")


if __name__ == "__main__":
    main()
