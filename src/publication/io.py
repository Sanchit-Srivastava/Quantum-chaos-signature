"""Plain-file input and output for the manuscript calculations."""

from __future__ import annotations

import csv
from dataclasses import asdict, is_dataclass
from hashlib import sha256
import json
import shutil
from pathlib import Path
import tempfile
from typing import Any, Mapping

import numpy as np
import yaml


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
_RESULT_SUFFIXES = {".npz", ".json", ".yaml", ".csv", ".pdf", ".png"}


def resolve_path(path: str | Path) -> Path:
    """Resolve a path from the repository root."""

    value = Path(path).expanduser()
    if not value.is_absolute():
        value = REPOSITORY_ROOT / value
    return value.resolve()


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML calculation file."""

    config_path = resolve_path(path)
    if config_path.suffix.lower() not in {".yaml", ".yml"}:
        raise ValueError("calculation files must use YAML")
    if not config_path.is_file():
        raise FileNotFoundError(f"config file not found: {config_path}")
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("config must contain a top-level mapping")
    return payload


def jsonable(value: Any) -> Any:
    """Convert NumPy and dataclass values to ordinary JSON values."""

    if is_dataclass(value):
        return jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def file_sha256(path: str | Path) -> str:
    """Return the SHA-256 checksum of a file."""

    digest = sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_data(path: str | Path) -> dict[str, np.ndarray]:
    """Load a NumPy result bundle without allowing pickled objects."""

    data_path = resolve_path(path)
    if not data_path.is_file():
        raise FileNotFoundError(f"input data not found: {data_path}")
    with np.load(data_path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def write_json(path: str | Path, payload: Any) -> Path:
    """Write an indented JSON file."""

    output = Path(path)
    output.write_text(
        json.dumps(jsonable(payload), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return output


def write_data(path: str | Path, arrays: Mapping[str, Any]) -> Path:
    """Write numeric arrays to a compressed NumPy file."""

    prepared: dict[str, np.ndarray] = {}
    for name, value in arrays.items():
        array = np.asarray(value)
        if array.dtype == object:
            raise TypeError(f"data field {name!r} would require an object array")
        prepared[str(name)] = array
    output = Path(path)
    np.savez_compressed(output, **prepared)
    return output


def write_csv(path: str | Path, columns: Mapping[str, Any]) -> Path:
    """Write equal-length scalar columns as a conventional CSV table."""

    names = list(columns)
    values = [np.asarray(columns[name]).reshape(-1) for name in names]
    if not names or len({value.size for value in values}) != 1:
        raise ValueError("CSV columns must be nonempty and have equal lengths")
    if any(value.dtype == object for value in values):
        raise TypeError("CSV columns must contain ordinary scalars")
    output = Path(path)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(names)
        for row in zip(*values, strict=True):
            cells = []
            for value in row:
                item = value.item() if isinstance(value, np.generic) else value
                cells.append(
                    ""
                    if isinstance(item, float) and not np.isfinite(item)
                    else item
                )
            writer.writerow(cells)
    return output


def _prepare_output(path: Path, overwrite: bool) -> None:
    """Create an output directory, removing only known result files if requested."""

    _validate_output(path, overwrite)
    if path.exists() and any(path.iterdir()):
        for child in path.iterdir():
            child.unlink()
    path.mkdir(parents=True, exist_ok=True)


def _validate_output(path: Path, overwrite: bool) -> None:
    """Validate an output target without modifying its existing contents."""

    if path == REPOSITORY_ROOT or path in REPOSITORY_ROOT.parents:
        raise ValueError(
            "output_dir cannot be the repository root or one of its parents"
        )
    try:
        relative = path.relative_to(REPOSITORY_ROOT)
    except ValueError:
        pass
    else:
        if not relative.parts or relative.parts[0] != "results":
            raise ValueError(
                "output directories inside the repository must be in results/"
            )
    if path.is_symlink() or (path.exists() and not path.is_dir()):
        raise ValueError(f"output_dir is not an ordinary directory: {path}")
    if path.exists() and any(path.iterdir()):
        if not overwrite:
            raise FileExistsError(f"output directory is not empty: {path}")
        unknown = [
            child.name
            for child in path.iterdir()
            if not child.is_file() or child.suffix.lower() not in _RESULT_SUFFIXES
        ]
        if unknown:
            raise FileExistsError(
                "output directory contains files not created by this workflow: "
                + ", ".join(sorted(unknown))
            )


def estimate_result_bytes(config: Mapping[str, Any]) -> int:
    """Return a conservative result-size estimate from the declared schema."""

    experiment = str(config.get("experiment", ""))
    params = config.get("parameters", {})
    if not isinstance(params, Mapping):
        return 100_000_000
    if experiment == "hybrid_phase_space":
        resolution = int(params.get("resolution", 0))
        n_steps = int(params.get("n_steps", 0))
        entries = max(0, resolution) ** 2 * max(0, n_steps)
        kcbs = params.get("kcbs", {})
        policy = (
            str(kcbs.get("constraint_policy", "penalty_gate"))
            if isinstance(kcbs, Mapping)
            else "penalty_gate"
        )
        bytes_per_entry = 50 if policy == "feasible_slsqp" else 27
        return int(100_000_000 + 1.5 * entries * bytes_per_entry)
    if experiment == "global_soft_occupancy":
        entries = (
            max(0, int(params.get("n_kappa", 0)))
            * max(0, int(params.get("n_samples", 0)))
            * max(0, int(params.get("n_steps", 0)))
        )
        return int(100_000_000 + 1.5 * entries * 27)
    return 100_000_000


def _plot_settings(config: Mapping[str, Any]) -> tuple[tuple[str, ...], int]:
    """Validate plot settings shared by preflight and result saving."""

    requested = config.get("plot_formats", ["pdf"])
    if isinstance(requested, str):
        requested = [requested]
    if not isinstance(requested, (list, tuple)) or not requested:
        raise ValueError("plot_formats must be a nonempty list of pdf or png")
    formats = tuple(str(suffix).lower().lstrip(".") for suffix in requested)
    if any(extension not in {"pdf", "png"} for extension in formats):
        raise ValueError("plot_formats may contain only pdf and png")
    try:
        dpi = int(config.get("plot_dpi", 300))
    except (TypeError, ValueError) as exc:
        raise ValueError("plot_dpi must be a positive integer") from exc
    if dpi <= 0:
        raise ValueError("plot_dpi must be a positive integer")
    return formats, dpi


def preflight_output(
    config: Mapping[str, Any], *, overwrite: bool = False
) -> dict[str, int | str]:
    """Check the output target and disk headroom before a calculation starts."""

    output = resolve_path(config.get("output_dir", "results/run"))
    _validate_output(output, overwrite)
    _plot_settings(config)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_test_directory = output if output.exists() else output.parent
    with tempfile.NamedTemporaryFile(
        prefix=".publication-write-test-", dir=write_test_directory
    ) as handle:
        handle.write(b"ok")
        handle.flush()
    estimate = estimate_result_bytes(config)
    minimum_free = max(250_000_000, 2 * estimate)
    free = int(shutil.disk_usage(write_test_directory).free)
    if free < minimum_free:
        raise OSError(
            f"output preflight requires {minimum_free} free bytes but found {free}"
        )
    return {
        "output_dir": str(output),
        "estimated_result_bytes": estimate,
        "minimum_free_bytes": minimum_free,
        "free_bytes_at_start": free,
    }


def save_results(
    config: Mapping[str, Any],
    arrays: Mapping[str, Any],
    summary: Mapping[str, Any],
    figures: Mapping[str, Any],
    tables: Mapping[str, Mapping[str, Any]],
    *,
    overwrite: bool = False,
) -> Path:
    """Save one calculation using YAML, NPZ, JSON, CSV, and figure files."""

    output = resolve_path(config.get("output_dir", "results/run"))
    _prepare_output(output, overwrite)
    (output / "config.yaml").write_text(
        yaml.safe_dump(jsonable(config), sort_keys=False), encoding="utf-8"
    )
    write_data(output / "data.npz", arrays)
    write_json(output / "summary.json", summary)
    for name, columns in tables.items():
        write_csv(output / f"{name}.csv", columns)

    formats, dpi = _plot_settings(config)
    try:
        for name, figure in figures.items():
            for extension in formats:
                figure.savefig(
                    output / f"{name}.{extension}", dpi=dpi, bbox_inches="tight"
                )
    except Exception as exc:
        failed_summary = dict(summary)
        reason = f"figure saving failed: {type(exc).__name__}: {exc}"
        previous = failed_summary.get("paper_quality_failure")
        failed_summary["paper_quality_status"] = "failed"
        failed_summary["paper_quality_failure"] = (
            f"{previous}; {reason}" if previous else reason
        )
        write_json(output / "summary.json", failed_summary)
        raise RuntimeError(
            f"{reason}; diagnostic bundle saved to {output}"
        ) from exc
    finally:
        if figures:
            import matplotlib.pyplot as plt

            for figure in figures.values():
                plt.close(figure)
    return output
