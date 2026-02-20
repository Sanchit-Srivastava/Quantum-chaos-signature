"""
Structured output management for experiments.

This module provides a comprehensive system for organizing experiment outputs
with consistent directory structure, automatic naming, and metadata tracking.

Standard output structure:
    experiment_name_YYYYMMDD_HHMMSS/
    ├── config.json          # Experiment configuration
    ├── metadata.json        # Runtime metadata (git, env, timing)
    ├── data/               # Numerical results
    │   ├── raw/           # Raw data files
    │   ├── processed/     # Processed/derived data
    │   └── checkpoints/   # Intermediate checkpoints
    ├── plots/              # Visualizations
    │   ├── main/          # Primary plots
    │   ├── diagnostics/   # Diagnostic plots
    │   └── animations/    # Animated visualizations
    ├── reports/            # Generated reports
    │   ├── summary.md     # Markdown summary
    │   ├── report.html    # HTML report
    │   └── figures/       # Report figures
    └── logs/              # Execution logs
"""

from __future__ import annotations

import os
import json
import shutil
import warnings
import subprocess
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List, Optional, Union, Tuple
from dataclasses import dataclass, field, asdict
import numpy as np

RESULTS_DIR_ENV = "CONTEXTUALITY_RESULTS_DIR"


def get_results_base_dir() -> Path:
    """Return base results directory, honoring environment override."""
    override = os.environ.get(RESULTS_DIR_ENV)
    if override:
        return Path(override).expanduser()
    return Path("results")


def resolve_results_path(target: Union[str, Path]) -> Path:
    """Resolve a results-relative path using the configured base directory."""
    path = Path(target)
    if path.is_absolute():
        return path

    base_override = os.environ.get(RESULTS_DIR_ENV)
    if not base_override:
        return path

    base_dir = Path(base_override).expanduser()
    parts = path.parts
    if parts and parts[0] == "results":
        relative = Path(*parts[1:]) if len(parts) > 1 else Path()
    else:
        relative = path
    return base_dir / relative


try:
    import pandas as pd  # type: ignore

    HAS_PANDAS = True
except ImportError:
    pd = None  # type: ignore
    HAS_PANDAS = False

try:
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    HAS_MATPLOTLIB = True
except ImportError:
    plt = None  # type: ignore
    Figure = None  # type: ignore
    HAS_MATPLOTLIB = False


@dataclass
class OutputConfig:
    """Configuration for output management."""

    base_dir: str = "results"
    experiment_name: str = "experiment"
    timestamp_format: str = "%Y%m%d_%H%M%S"
    create_subdirs: bool = True

    # Subdirectory names
    data_dir: str = "data"
    plots_dir: str = "plots"
    reports_dir: str = "reports"
    logs_dir: str = "logs"

    # Data subdirectories
    raw_data_dir: str = "raw"
    processed_data_dir: str = "processed"
    checkpoints_dir: str = "checkpoints"

    # Plot subdirectories
    main_plots_dir: str = "main"
    diagnostics_plots_dir: str = "diagnostics"
    animations_dir: str = "animations"

    # File naming
    use_timestamps: bool = True
    file_prefix: Optional[str] = None

    # Metadata options
    track_git: bool = True
    track_environment: bool = True
    track_system: bool = True

    # Compression
    compress_data: bool = False
    compression_level: int = 6

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


class OutputManager:
    """Manages structured output for experiments."""

    def __init__(
        self,
        config: Optional[OutputConfig] = None,
        custom_timestamp: Optional[str] = None,
    ):
        """
        Initialize output manager.

        Args:
            config: Output configuration
            custom_timestamp: Custom timestamp string (overrides auto-generation)
        """
        self.config = config or OutputConfig()

        # Normalize base directory to honor env override
        self.config.base_dir = str(resolve_results_path(self.config.base_dir))

        # Generate or use custom timestamp
        if custom_timestamp:
            self.timestamp = custom_timestamp
        else:
            self.timestamp = datetime.now().strftime(self.config.timestamp_format)

        # Create root directory
        self.root_dir = self._create_root_directory()

        # Create subdirectories
        self.dirs: Dict[str, Path] = {}
        if self.config.create_subdirs:
            self._create_subdirectories()

        # Track created files
        self.created_files: List[Path] = []

        # Metadata
        self.metadata: Dict[str, Any] = {
            "timestamp": self.timestamp,
            "experiment_name": self.config.experiment_name,
            "output_config": self.config.to_dict(),
        }

        # Collect initial metadata
        self._collect_metadata()

    def _create_root_directory(self) -> Path:
        """Create and return root output directory."""
        dir_name = f"{self.config.experiment_name}_{self.timestamp}"
        root = Path(self.config.base_dir) / dir_name
        root.mkdir(parents=True, exist_ok=True)
        return root

    def _create_subdirectories(self) -> None:
        """Create standard subdirectory structure."""
        # Main directories
        self.dirs["data"] = self.root_dir / self.config.data_dir
        self.dirs["plots"] = self.root_dir / self.config.plots_dir
        self.dirs["reports"] = self.root_dir / self.config.reports_dir
        self.dirs["logs"] = self.root_dir / self.config.logs_dir

        # Data subdirectories
        self.dirs["raw_data"] = self.dirs["data"] / self.config.raw_data_dir
        self.dirs["processed_data"] = self.dirs["data"] / self.config.processed_data_dir
        self.dirs["checkpoints"] = self.dirs["data"] / self.config.checkpoints_dir

        # Plot subdirectories
        self.dirs["main_plots"] = self.dirs["plots"] / self.config.main_plots_dir
        self.dirs["diagnostics_plots"] = (
            self.dirs["plots"] / self.config.diagnostics_plots_dir
        )
        self.dirs["animations"] = self.dirs["plots"] / self.config.animations_dir

        # Report subdirectories
        self.dirs["report_figures"] = self.dirs["reports"] / "figures"

        # Create all directories
        for dir_path in self.dirs.values():
            dir_path.mkdir(parents=True, exist_ok=True)

    def _collect_metadata(self) -> None:
        """Collect system and environment metadata."""
        if self.config.track_git:
            self.metadata["git"] = self._get_git_info()

        if self.config.track_environment:
            self.metadata["environment"] = self._get_environment_info()

        if self.config.track_system:
            self.metadata["system"] = self._get_system_info()

    def _get_git_info(self) -> Dict[str, Any]:
        """Get git repository information."""
        info = {}
        try:
            # Get current commit hash
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode == 0:
                info["commit"] = result.stdout.strip()

                # Get short hash
                result = subprocess.run(
                    ["git", "rev-parse", "--short", "HEAD"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if result.returncode == 0:
                    info["commit_short"] = result.stdout.strip()

            # Get branch name
            result = subprocess.run(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode == 0:
                info["branch"] = result.stdout.strip()

            # Check for uncommitted changes
            result = subprocess.run(
                ["git", "status", "--porcelain"],
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode == 0:
                info["has_uncommitted_changes"] = bool(result.stdout.strip())
        except Exception:
            pass

        return info

    def _get_environment_info(self) -> Dict[str, str]:
        """Get environment variable information."""
        info = {}

        # Collect relevant environment variables
        relevant_prefixes = ["CONTEXTUALITY_", "OMP_", "MKL_", "OPENBLAS_"]
        for key, value in os.environ.items():
            if any(key.startswith(prefix) for prefix in relevant_prefixes):
                info[key] = value

        # Add Python path
        import sys

        info["python_executable"] = sys.executable
        info["python_version"] = sys.version

        return info

    def _get_system_info(self) -> Dict[str, Any]:
        """Get system information."""
        import platform

        info = {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "node": platform.node(),
        }

        # Get CPU count
        try:
            import multiprocessing

            info["cpu_count"] = str(multiprocessing.cpu_count())
        except Exception:
            pass

        return info

    def get_path(self, subdir: str = "", filename: Optional[str] = None) -> Path:
        """
        Get path for a file in specified subdirectory.

        Args:
            subdir: Subdirectory name (e.g., "data", "plots", "raw_data")
            filename: Optional filename

        Returns:
            Path object for the directory or file
        """
        if subdir and subdir in self.dirs:
            base_path = self.dirs[subdir]
        elif subdir:
            # Create custom subdirectory
            base_path = self.root_dir / subdir
            base_path.mkdir(parents=True, exist_ok=True)
        else:
            base_path = self.root_dir

        if filename:
            return base_path / filename
        return base_path

    def save_config(
        self, config: Dict[str, Any], filename: str = "config.json"
    ) -> Path:
        """Save configuration to JSON file."""
        filepath = self.root_dir / filename
        with open(filepath, "w") as f:
            json.dump(config, f, indent=2, default=str)
        self.created_files.append(filepath)
        return filepath

    def save_metadata(self, additional: Optional[Dict[str, Any]] = None) -> Path:
        """Save metadata to JSON file."""
        metadata = self.metadata.copy()
        if additional:
            metadata.update(additional)

        # Add file listing
        metadata["created_files"] = [
            str(f.relative_to(self.root_dir)) for f in self.created_files
        ]

        filepath = self.root_dir / "metadata.json"
        with open(filepath, "w") as f:
            json.dump(metadata, f, indent=2, default=str)
        return filepath

    def save_data(
        self,
        data: Union[np.ndarray, Dict[str, np.ndarray]],
        name: str,
        subdir: str = "raw_data",
        format: str = "npz",
        **kwargs,
    ) -> Path:
        """
        Save numerical data.

        Args:
            data: Data to save (array or dict of arrays)
            name: Base name for the file
            subdir: Subdirectory to save in
            format: Output format ('npz', 'npy', 'json', 'csv')
            **kwargs: Additional arguments for save function

        Returns:
            Path to saved file
        """
        # Add timestamp if configured
        if self.config.use_timestamps:
            timestamp = datetime.now().strftime("%H%M%S")
            filename = f"{name}_{timestamp}.{format}"
        else:
            filename = f"{name}.{format}"

        filepath = self.get_path(subdir, filename)

        if format == "npz":
            if isinstance(data, dict):
                if self.config.compress_data:
                    np.savez_compressed(str(filepath), **data)  # type: ignore
                else:
                    np.savez(str(filepath), **data)  # type: ignore
            else:
                if self.config.compress_data:
                    np.savez_compressed(str(filepath), data=data)  # type: ignore
                else:
                    np.savez(str(filepath), data=data)  # type: ignore
        elif format == "npy":
            if isinstance(data, dict):
                # Save dict as npz for npy format
                if self.config.compress_data:
                    np.savez_compressed(str(filepath.with_suffix(".npz")), **data)  # type: ignore
                else:
                    np.savez(str(filepath.with_suffix(".npz")), **data)  # type: ignore
            else:
                np.save(filepath, data, **kwargs)
        elif format == "json":
            # Convert numpy arrays to lists for JSON serialization
            if isinstance(data, np.ndarray):
                data = data.tolist()
            elif isinstance(data, dict):
                data = {
                    k: v.tolist() if isinstance(v, np.ndarray) else v
                    for k, v in data.items()
                }

            with open(filepath, "w") as f:
                json.dump(data, f, indent=2, **kwargs)
        elif format == "csv":
            if HAS_PANDAS:
                if isinstance(data, dict):
                    df = pd.DataFrame(data)  # type: ignore
                elif isinstance(data, np.ndarray):
                    if data.ndim == 1:
                        df = pd.DataFrame({"data": data})  # type: ignore
                    else:
                        df = pd.DataFrame(data)  # type: ignore
                else:
                    df = pd.DataFrame(data)  # type: ignore
                df.to_csv(filepath, **kwargs)  # type: ignore
            else:
                # Fallback to numpy savetxt for 2D arrays
                if isinstance(data, np.ndarray) and data.ndim <= 2:
                    np.savetxt(filepath, data, delimiter=",", **kwargs)
                else:
                    warnings.warn(
                        "CSV format requires pandas for complex data. Saving as npz instead."
                    )
                    format = "npz"
                    filename = filename.replace(".csv", ".npz")
                    filepath = self.get_path(subdir, filename)
                    if self.config.compress_data:
                        np.savez_compressed(str(filepath), data=data)  # type: ignore
                    else:
                        np.savez(str(filepath), data=data)  # type: ignore
        else:
            raise ValueError(f"Unsupported format: {format}")

        self.created_files.append(filepath)
        return filepath

    def save_plot(
        self,
        fig: Optional[Any] = None,
        name: str = "plot",
        subdir: str = "main_plots",
        format: str = "png",
        dpi: int = 100,
        **kwargs,
    ) -> Optional[Path]:
        """
        Save matplotlib figure.

        Args:
            fig: Matplotlib figure (uses current figure if None)
            name: Base name for the file
            subdir: Subdirectory to save in
            format: Output format (png, pdf, svg, etc.)
            dpi: Resolution for raster formats
            **kwargs: Additional arguments for savefig

        Returns:
            Path to saved file or None if matplotlib not available
        """
        if not HAS_MATPLOTLIB:
            warnings.warn("Matplotlib not available, skipping plot save")
            return None

        if fig is None:
            fig = plt.gcf()  # type: ignore

        # Add timestamp if configured
        if self.config.use_timestamps:
            timestamp = datetime.now().strftime("%H%M%S")
            filename = f"{name}_{timestamp}.{format}"
        else:
            filename = f"{name}.{format}"

        filepath = self.get_path(subdir, filename)

        # Save figure
        fig.savefig(filepath, dpi=dpi, bbox_inches="tight", **kwargs)

        self.created_files.append(filepath)
        return filepath

    def save_text(
        self, content: str, name: str, subdir: str = "", extension: str = "txt"
    ) -> Path:
        """
        Save text content to file.

        Args:
            content: Text content to save
            name: Base name for the file
            subdir: Subdirectory to save in
            extension: File extension

        Returns:
            Path to saved file
        """
        # Add timestamp if configured
        if self.config.use_timestamps and not name.endswith(f".{extension}"):
            timestamp = datetime.now().strftime("%H%M%S")
            filename = f"{name}_{timestamp}.{extension}"
        else:
            filename = (
                f"{name}.{extension}" if not name.endswith(f".{extension}") else name
            )

        filepath = self.get_path(subdir, filename)

        with open(filepath, "w") as f:
            f.write(content)

        self.created_files.append(filepath)
        return filepath

    def create_checkpoint(
        self,
        data: Dict[str, Any],
        iteration: Optional[int] = None,
        name: str = "checkpoint",
    ) -> Path:
        """
        Create a checkpoint with current state.

        Args:
            data: Data to checkpoint
            iteration: Optional iteration number
            name: Base name for checkpoint

        Returns:
            Path to checkpoint file
        """
        if iteration is not None:
            checkpoint_name = f"{name}_iter_{iteration:06d}"
        else:
            checkpoint_name = f"{name}_{self.timestamp}"

        return self.save_data(data, checkpoint_name, subdir="checkpoints", format="npz")

    def load_checkpoint(self, checkpoint: Union[str, Path, int]) -> Dict[str, Any]:
        """
        Load a checkpoint.

        Args:
            checkpoint: Checkpoint identifier (path, name, or iteration number)

        Returns:
            Checkpoint data
        """
        if isinstance(checkpoint, int):
            # Find checkpoint by iteration
            pattern = f"checkpoint_iter_{checkpoint:06d}.npz"
            checkpoint_files = list(self.dirs["checkpoints"].glob(pattern))
            if not checkpoint_files:
                raise FileNotFoundError(
                    f"No checkpoint found for iteration {checkpoint}"
                )
            checkpoint_path = checkpoint_files[0]
        elif isinstance(checkpoint, str) and not Path(checkpoint).exists():
            # Try to find in checkpoints directory
            checkpoint_path = self.dirs["checkpoints"] / checkpoint
            if not checkpoint_path.exists():
                checkpoint_path = self.dirs["checkpoints"] / f"{checkpoint}.npz"
        else:
            checkpoint_path = Path(checkpoint)

        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        data = np.load(checkpoint_path, allow_pickle=True)
        return dict(data)

    def create_summary(self) -> Dict[str, Any]:
        """
        Create a summary of the output directory.

        Returns:
            Summary dictionary
        """
        summary = {
            "root_directory": str(self.root_dir),
            "timestamp": self.timestamp,
            "experiment_name": self.config.experiment_name,
            "created_files": len(self.created_files),
            "subdirectories": {},
        }

        # Count files in each subdirectory
        for name, path in self.dirs.items():
            if path.exists():
                file_count = len(list(path.glob("*")))
                if file_count > 0:
                    summary["subdirectories"][name] = {
                        "path": str(path.relative_to(self.root_dir)),
                        "files": file_count,
                    }

        # Get total size
        total_size = 0
        for file_path in self.root_dir.rglob("*"):
            if file_path.is_file():
                total_size += file_path.stat().st_size

        summary["total_size_bytes"] = total_size
        summary["total_size_mb"] = round(total_size / (1024 * 1024), 2)

        return summary

    def cleanup(self, keep_data: bool = True, keep_plots: bool = True) -> None:
        """
        Clean up output directory.

        Args:
            keep_data: Whether to keep data files
            keep_plots: Whether to keep plot files
        """
        if not keep_data and self.dirs.get("data"):
            shutil.rmtree(self.dirs["data"], ignore_errors=True)

        if not keep_plots and self.dirs.get("plots"):
            shutil.rmtree(self.dirs["plots"], ignore_errors=True)

        # Remove empty directories
        for path in sorted(self.root_dir.rglob("*"), reverse=True):
            if path.is_dir() and not list(path.iterdir()):
                path.rmdir()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - save metadata."""
        self.save_metadata()
        return False


def create_output_manager(
    experiment_name: str, base_dir: str = "results", **kwargs
) -> OutputManager:
    """
    Convenience function to create an OutputManager.

    Args:
        experiment_name: Name of the experiment
        base_dir: Base directory for outputs
        **kwargs: Additional configuration options

    Returns:
        Configured OutputManager instance
    """
    config = OutputConfig(experiment_name=experiment_name, base_dir=base_dir, **kwargs)
    return OutputManager(config)
