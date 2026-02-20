"""Lightweight markdown report generation utilities.

This module provides a minimal facility to turn an experiment output
folder (produced by OutputManager) into a human
readable markdown summary. It intentionally avoids heavy dependencies
(pandas, jinja2, etc.) and only uses the standard library + numpy (if
available) so that reports can be generated in constrained environments.

Typical usage:

    from pathlib import Path
    from src.utils.reporting import generate_markdown_report

    report_path = generate_markdown_report(Path("results/exp_20250912_010203"))

The generator is resilient: missing sections are skipped gracefully.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence
import json
import textwrap
import datetime as _dt
import os

# Optional numpy dependency (only for light stats if present)
try:  # pragma: no cover - optional
    import numpy as _np

    _HAS_NUMPY = True
except Exception:  # pragma: no cover - optional
    _np = None  # type: ignore
    _HAS_NUMPY = False

__all__ = [
    "discover_outputs",
    "collect_basic_metrics",
    "generate_markdown_report",
]

PLOT_EXTS = {".png", ".jpg", ".jpeg", ".svg", ".pdf"}
DATA_EXTS = {".npz", ".npy", ".json", ".csv"}


def _read_json(path: Path) -> Dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def discover_outputs(output_dir: Path) -> Dict[str, Any]:
    """Discover files & basic structure under an experiment output directory.

    Supports both the structured layout (data/, plots/, reports/) and
    flat layouts containing a handful of top-level files.
    """
    output_dir = Path(output_dir)
    if not output_dir.exists():  # pragma: no cover - defensive
        raise FileNotFoundError(f"Output directory not found: {output_dir}")

    # Core known files
    config = _read_json(output_dir / "config.json") or _read_json(
        output_dir / "run_config.json"
    )
    metadata = _read_json(output_dir / "metadata.json") or _read_json(
        output_dir / "manifest.json"
    )

    # Subdirectories (new style)
    data_root = output_dir / "data"
    plots_root = output_dir / "plots"
    reports_root = output_dir / "reports"

    def _gather(root: Path, exts: set[str]) -> List[Path]:
        if not root.exists():
            return []
        return sorted(
            [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts]
        )

    # New style categorized
    raw_data = _gather(data_root / "raw", DATA_EXTS)
    processed_data = _gather(data_root / "processed", DATA_EXTS)
    checkpoints = _gather(data_root / "checkpoints", {".npz"})

    main_plots = _gather(plots_root / "main", PLOT_EXTS)
    diag_plots = _gather(plots_root / "diagnostics", PLOT_EXTS)
    animations = _gather(plots_root / "animations", {".gif", ".mp4"})

    # Fallback discovery (top level)
    top_level_data = []
    top_level_plots = []
    for p in output_dir.iterdir():
        if not p.is_file():
            continue
        if p.suffix.lower() in DATA_EXTS:
            top_level_data.append(p)
        elif p.suffix.lower() in PLOT_EXTS:
            top_level_plots.append(p)

    return {
        "root": output_dir,
        "config": config,
        "metadata": metadata,
        "raw_data": raw_data,
        "processed_data": processed_data,
        "checkpoints": checkpoints,
        "main_plots": main_plots,
        "diagnostic_plots": diag_plots,
        "animations": animations,
        "legacy_data": top_level_data,
        "legacy_plots": top_level_plots,
        "reports_root": reports_root if reports_root.exists() else None,
    }


def collect_basic_metrics(discovered: Dict[str, Any]) -> Dict[str, Any]:
    """Derive lightweight metrics from discovered outputs.

    If numpy is available and a single npz file with numeric arrays is
    present, compute simple aggregates (min/max/mean) for small arrays.
    This remains intentionally shallow to avoid performance overhead.
    """
    metrics: Dict[str, Any] = {}

    if not _HAS_NUMPY:
        return metrics

    # Prefer processed data, then raw, then top-level
    candidate_lists = [
        discovered.get("processed_data") or [],
        discovered.get("raw_data") or [],
        discovered.get("legacy_data") or [],
    ]
    target = None
    for lst in candidate_lists:
        if lst:
            target = lst[0]
            break
    if target and target.suffix == ".npz":
        try:
            arrs = _np.load(target, allow_pickle=False)  # type: ignore
            sample_stats = {}
            for key in list(arrs.keys())[:5]:  # cap to first few
                a = arrs[key]
                try:
                    arr_ok = (
                        hasattr(a, "size")
                        and a.size > 0
                        and a.size <= 1_000_000
                        and hasattr(a, "min")
                        and hasattr(a, "max")
                        and hasattr(a, "mean")
                        and hasattr(a, "shape")
                    )
                except Exception:
                    arr_ok = False
                if arr_ok:
                    sample_stats[key] = {
                        "shape": list(a.shape),
                        "min": float(a.min()),
                        "max": float(a.max()),
                        "mean": float(a.mean()),
                    }
            if sample_stats:
                metrics["sample_data_stats"] = sample_stats
        except Exception:  # pragma: no cover - best effort only
            pass
    return metrics


def _rel(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except Exception:  # pragma: no cover
        return str(path)


def generate_markdown_report(
    output_dir: Path | str,
    report_filename: str = "report.md",
    embed_plots: bool = False,
    title: str | None = None,
    include_metrics: bool = True,
) -> Path:
    """Generate a markdown report for an experiment output directory.

    Args:
        output_dir: Path to experiment output directory.
        report_filename: Name of markdown file (written under reports/ if present, else root).
        embed_plots: If True, include image markdown linking to plot files.
        title: Optional override title.
        include_metrics: Whether to attempt lightweight numeric summaries.

    Returns:
        Path to generated markdown report.
    """
    output_dir = Path(output_dir)
    discovered = discover_outputs(output_dir)
    metrics = collect_basic_metrics(discovered) if include_metrics else {}

    root = discovered["root"]
    reports_root = discovered.get("reports_root") or root
    reports_root.mkdir(parents=True, exist_ok=True)
    report_path = reports_root / report_filename

    config = discovered.get("config")
    metadata = discovered.get("metadata")

    def _section(header: str) -> str:
        return f"\n## {header}\n\n"

    lines: List[str] = []
    title = (
        title or (config.get("name") if isinstance(config, dict) else None) or root.name
    )
    lines.append(f"# {title}")
    lines.append("")
    lines.append(f"Generated: {_dt.datetime.utcnow().isoformat(timespec='seconds')}Z")
    lines.append(f"Directory: `{root}`")

    # Configuration
    if config:
        lines.append(_section("Configuration"))
        keys_to_show = [k for k in config.keys() if k not in {"parameters", "params"}]
        for k in sorted(keys_to_show):
            lines.append(f"- **{k}**: {config[k]}")
        # Parameters block
        params = config.get("parameters") or config.get("params")
        if isinstance(params, dict) and params:
            lines.append("\n**Parameters:**")
            for k, v in sorted(params.items()):
                lines.append(f"- {k}: {v}")

    # Metadata
    if metadata:
        lines.append(_section("Metadata"))
        for k in sorted(metadata.keys()):
            if isinstance(metadata[k], (str, int, float, bool)):
                lines.append(f"- **{k}**: {metadata[k]}")
        git = metadata.get("git") if isinstance(metadata, dict) else None
        if isinstance(git, dict) and git:
            lines.append("\n**Git:**")
            for k, v in git.items():
                lines.append(f"- {k}: {v}")

    # Files overview
    lines.append(_section("Files"))

    def _add_file_group(label: str, files: Sequence[Path]):
        if files:
            lines.append(f"**{label}** ({len(files)}):")
            for p in files[:25]:  # cap list
                lines.append(f"- {_rel(p, root)}")
            if len(files) > 25:
                lines.append(f"- ... ({len(files) - 25} more)")
            lines.append("")

    _add_file_group("Raw Data", discovered.get("raw_data", []))
    _add_file_group("Processed Data", discovered.get("processed_data", []))
    _add_file_group("Checkpoints", discovered.get("checkpoints", []))
    _add_file_group("Main Plots", discovered.get("main_plots", []))
    _add_file_group("Diagnostic Plots", discovered.get("diagnostic_plots", []))
    _add_file_group("Animations", discovered.get("animations", []))
    _add_file_group("Top-Level Data", discovered.get("legacy_data", []))
    _add_file_group("Top-Level Plots", discovered.get("legacy_plots", []))

    # Metrics
    if metrics:
        lines.append(_section("Metrics (Sample)"))
        sample = metrics.get("sample_data_stats") or {}
        if sample:
            for key, stat in sample.items():
                lines.append(
                    f"- **{key}** shape={stat['shape']} min={stat['min']:.4g} max={stat['max']:.4g} mean={stat['mean']:.4g}"
                )
        else:
            lines.append("No numeric sample metrics computed.")

    # Embedded plots (only list main/diagnostic)
    if embed_plots:
        plots: List[Path] = []
        plots.extend(discovered.get("main_plots") or [])
        plots.extend(discovered.get("diagnostic_plots") or [])
        if plots:
            lines.append(_section("Plots"))
            for p in plots[:30]:  # cap
                rel = _rel(p, root)
                if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".svg"}:
                    lines.append(f"![{p.stem}]({rel})")
                else:
                    lines.append(f"- {rel}")

    # Write file
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path
