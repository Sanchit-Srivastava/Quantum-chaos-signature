"""
Unified output management for all experiments.

This module ensures consistent output structure across all experiments:
    results/
    └── YYYY-MM-DD/
        └── experiment_name/
            ├── plots/
            │   └── experiment_YYYYMMDD_HHMMSS.png
            ├── data/
            │   └── experiment_YYYYMMDD_HHMMSS.npz
            └── experiment_<MMDD_HHMM>.md  (per-run report)
"""

import json
import subprocess
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, TYPE_CHECKING
import numpy as np

from .output_manager import resolve_results_path

if TYPE_CHECKING:
    from src.config import RunConfig

try:
    import matplotlib.pyplot as plt

    HAS_MATPLOTLIB = True
except ImportError:
    plt = None
    HAS_MATPLOTLIB = False


class UnifiedOutput:
    """Manages unified output structure for experiments."""

    def __init__(self, experiment_name: str, base_dir: Optional[Path] = None):
        """
        Initialize unified output manager.

        Args:
            experiment_name: Name of the experiment
            base_dir: Base output directory (default: results/)
        """
        self.experiment_name = experiment_name
        resolved_base = resolve_results_path(base_dir or Path("results"))
        self.base_dir = Path(resolved_base)

        # Setup directory structure
        self.date_str = datetime.now().strftime("%Y-%m-%d")
        self.datetime_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._setup_directories()

    def _setup_directories(self):
        """Create the unified directory structure."""
        # Create date-based directory structure
        self.date_dir = self.base_dir / self.date_str
        self.experiment_dir = self.date_dir / self.experiment_name
        self.plots_dir = self.experiment_dir / "plots"
        self.data_dir = self.experiment_dir / "data"

        # Create all directories
        for dir_path in [
            self.date_dir,
            self.experiment_dir,
            self.plots_dir,
            self.data_dir,
        ]:
            dir_path.mkdir(parents=True, exist_ok=True)

        # Define file paths
        run_stamp = datetime.now().strftime("%m%d_%H%M")
        self.log_path = (
            self.experiment_dir / f"{self.experiment_name}_{run_stamp}.md"
        )

    def get_plot_path(self, suffix: str = "") -> Path:
        """
        Get path for saving a plot with timestamp.

        Args:
            suffix: Optional suffix for the filename

        Returns:
            Path to save the plot
        """
        name = f"{self.experiment_name}{suffix}_{self.datetime_str}.png"
        return self.plots_dir / name

    def get_data_path(self, suffix: str = "") -> Path:
        """
        Get path for saving data with timestamp.

        Args:
            suffix: Optional suffix for the filename

        Returns:
            Path to save the data
        """
        name = f"{self.experiment_name}{suffix}_{self.datetime_str}.npz"
        return self.data_dir / name

    def save_plot(self, fig=None, suffix: str = "", dpi: int = 200) -> Path:
        """
        Save a matplotlib figure.

        Args:
            fig: Matplotlib figure or None for current figure
            suffix: Optional suffix for the filename
            dpi: DPI for saving the plot

        Returns:
            Path where the plot was saved
        """
        if not HAS_MATPLOTLIB or plt is None:
            raise ImportError("Matplotlib is required for saving plots")

        if fig is None:
            fig = plt.gcf()

        plot_path = self.get_plot_path(suffix)
        fig.savefig(plot_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)

        print(f"Saved plot: {plot_path}")
        return plot_path

    def save_data(self, suffix: str = "", **arrays) -> Path:
        """
        Save numpy arrays as compressed npz file.

        Args:
            suffix: Optional suffix for the filename
            **arrays: Numpy arrays to save

        Returns:
            Path where the data was saved
        """
        data_path = self.get_data_path(suffix)

        # Add timestamp to saved data
        save_dict = dict(arrays)
        save_dict["_timestamp"] = self.datetime_str

        np.savez_compressed(data_path, **save_dict)

        print(f"Saved data: {data_path}")
        return data_path

    def append_to_log(
        self,
        title: str,
        parameters: Dict[str, Any],
        results: Optional[Dict[str, Any]] = None,
        plot_path: Optional[Path] = None,
        data_path: Optional[Path] = None,
        runtime: Optional[float] = None,
    ) -> Path:
        """
        Append results to the markdown log.

        Args:
            title: Title for this run
            parameters: Parameters used for the run
            results: Optional results dictionary
            plot_path: Optional path to plot file
            data_path: Optional path to data file
            runtime: Optional runtime in seconds

        Returns:
            Path to the log file
        """
        # Check if file exists to determine if we need a header
        is_new_file = not self.log_path.exists()

        with open(self.log_path, "a") as f:
            if is_new_file:
                # Write header for new file
                f.write(f"# {self.experiment_name} - {self.date_str}\n\n")
                f.write(f"Log of {self.experiment_name} experiments.\n\n")
                f.write("---\n\n")

            # Write run entry
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            f.write(f"## {title} - {timestamp}\n\n")

            # Parameters
            f.write("### Parameters\n")
            f.write("```json\n")
            json.dump(parameters, f, indent=2, default=str)
            f.write("\n```\n\n")

            # Results
            if results:
                f.write("### Results\n")
                for key, value in results.items():
                    if isinstance(value, (int, float)):
                        if isinstance(value, float):
                            f.write(f"- **{key}:** {value:.6f}\n")
                        else:
                            f.write(f"- **{key}:** {value}\n")
                    elif isinstance(value, np.ndarray):
                        f.write(f"- **{key}:** array with shape {value.shape}\n")
                    else:
                        f.write(f"- **{key}:** {value}\n")
                f.write("\n")

            # Runtime
            if runtime is not None:
                f.write(f"**Runtime:** {runtime:.2f} seconds\n\n")

            # Output files
            if plot_path or data_path:
                f.write("### Output Files\n")
                if plot_path:
                    # Relative path for embedding
                    rel_path = plot_path.relative_to(self.experiment_dir)
                    f.write(f"- Plot: `{plot_path.name}`\n\n")
                    f.write(f"![{self.experiment_name}]({rel_path})\n\n")
                if data_path:
                    f.write(f"- Data: `{data_path.name}`\n")
                f.write("\n")

            # Git info
            git_info = self._get_git_info()
            if git_info:
                f.write(
                    f"**Git:** {git_info.get('branch', 'unknown')}@{git_info.get('commit', 'unknown')}"
                )
                if not git_info.get("clean", True):
                    f.write(" (uncommitted changes)")
                f.write("\n")

            f.write("\n---\n\n")

        print(f"Updated log: {self.log_path}")

        # Write a per-run manifest.json in the experiment directory
        try:
            from src.runtime import run_manifest as _run_manifest

            extras = {
                "report": str(self.log_path),
                "experiment": self.experiment_name,
                "datetime_str": self.datetime_str,
            }
            if plot_path:
                extras["plot"] = str(plot_path)
            if data_path:
                extras["data"] = str(data_path)
            _run_manifest(self.experiment_dir, **extras)
        except Exception:
            pass


        return self.log_path

    def _get_git_info(self) -> Dict[str, Any]:
        """Get current git commit and status."""
        info = {}
        try:
            # Get commit hash
            commit = (
                subprocess.check_output(
                    ["git", "rev-parse", "--short", "HEAD"],
                    stderr=subprocess.DEVNULL,
                    cwd=Path(__file__).parent.parent.parent,
                )
                .decode()
                .strip()
            )
            info["commit"] = commit

            # Check if working directory is clean
            status = (
                subprocess.check_output(
                    ["git", "status", "--porcelain"],
                    stderr=subprocess.DEVNULL,
                    cwd=Path(__file__).parent.parent.parent,
                )
                .decode()
                .strip()
            )
            info["clean"] = len(status) == 0

            # Get branch name
            branch = (
                subprocess.check_output(
                    ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                    stderr=subprocess.DEVNULL,
                    cwd=Path(__file__).parent.parent.parent,
                )
                .decode()
                .strip()
            )
            info["branch"] = branch
        except Exception:
            pass

        return info


def get_unified_output(
    experiment_name: str, config: Optional["RunConfig"] = None
) -> UnifiedOutput:
    """
    Get a UnifiedOutput instance for an experiment.

    Args:
        experiment_name: Name of the experiment
        config: Optional RunConfig to extract base directory from

    Returns:
        UnifiedOutput instance
    """
    base_dir = None
    if config and hasattr(config, "output_path"):
        # Use the parent of the output path to ensure we're in results/
        base_dir = (
            config.output_path
            if config.output_path.name == "results"
            else Path("results")
        )

    return UnifiedOutput(experiment_name, base_dir)
