"""
Unified runtime with standardized output management.

Output structure:
    results/
    └── YYYY-MM-DD/
        └── experiment_name/
            ├── plots/
            │   └── experiment_YYYYMMDD_HHMMSS.png
            ├── data/
            │   └── experiment_YYYYMMDD_HHMMSS.npz
            └── experiment_<MMDD_HHMM>.md  (per-run report)

All experiments MUST save their results using this unified structure:
- Results are saved in results/ directory in project root
- Inside results/, a subdirectory with current date stamp (YYYY-MM-DD) is created
- Each experiment has its own subdirectory within the date directory
- PNG files are saved in plots/ subdirectory with timestamp in filename
- Data files are saved in data/ subdirectory with timestamp in filename
- A markdown log file accumulates all runs for that date with embedded plots
"""

import os
import json
import time
import subprocess
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, Optional, Callable, Tuple
import numpy as np
import base64
from io import BytesIO

# Optional imports
try:
    import matplotlib.pyplot as plt

    HAS_MATPLOTLIB = True
except ImportError:
    plt = None
    HAS_MATPLOTLIB = False


class UnifiedExperimentRunner:
    """Experiment runner with unified output structure."""

    def __init__(self, experiment_name: str, config: Dict[str, Any]):
        """
        Initialize runner with experiment name and config.

        Args:
            experiment_name: Name of the experiment
            config: Full configuration dictionary
        """
        self.experiment_name = experiment_name
        self.config = config
        self.start_time: Optional[float] = None
        self.end_time: Optional[float] = None
        self.metadata: Dict[str, Any] = {}

        # Setup output paths
        self.date_str = datetime.now().strftime("%Y-%m-%d")
        self.datetime_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.setup_output_paths()

        # Set random seed if specified
        seed = config.get("seed")
        if seed is not None:
            np.random.seed(seed)
            self.metadata["seed"] = seed

    def setup_output_paths(self) -> None:
        """Setup the unified output directory structure."""
        # Base output directory (can be overridden by config)
        base_output = Path(self.config.get("output_dir", "results"))

        # Create date-based directory structure
        self.date_dir = base_output / self.date_str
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
        self.plot_path = (
            self.plots_dir / f"{self.experiment_name}_{self.datetime_str}.png"
        )
        self.data_path = (
            self.data_dir / f"{self.experiment_name}_{self.datetime_str}.npz"
        )

    def get_git_info(self) -> Dict[str, str]:
        """Get current git commit and status."""
        info = {}
        try:
            # Get commit hash
            commit = (
                subprocess.check_output(
                    ["git", "rev-parse", "--short", "HEAD"],
                    stderr=subprocess.DEVNULL,
                    cwd=Path(__file__).parent.parent,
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
                    cwd=Path(__file__).parent.parent,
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
                    cwd=Path(__file__).parent.parent,
                )
                .decode()
                .strip()
            )
            info["branch"] = branch
        except Exception:
            pass

        return info

    def collect_metadata(self) -> Dict[str, Any]:
        """Collect experiment metadata."""
        runtime = None
        if self.end_time is not None and self.start_time is not None:
            runtime = self.end_time - self.start_time

        metadata = {
            "experiment": self.experiment_name,
            "timestamp": datetime.now().isoformat(),
            "datetime_str": self.datetime_str,
            "parameters": self.config.get("parameters", self.config.get("params", {})),
            "runtime_seconds": runtime,
            "environment": {
                "workers": self.config.get("workers"),
                "seed": self.metadata.get("seed"),
            },
            "git": self.get_git_info(),
            "output_paths": {
                "plot": str(self.plot_path),
                "data": str(self.data_path),
                "log": str(self.log_path),
            },
        }

        # Add any additional metadata collected during run
        for key, value in self.metadata.items():
            if key not in ["seed"]:  # Avoid duplicates
                metadata[key] = value

        return metadata

    def append_to_log(self, results: Dict[str, Any], plot_saved: bool = False) -> None:
        """
        Append results to the markdown log file.

        Args:
            results: Results dictionary from the experiment
            plot_saved: Whether a plot was saved
        """
        metadata = self.collect_metadata()

        # Check if file exists to determine if we need a header
        is_new_file = not self.log_path.exists()

        with open(self.log_path, "a") as f:
            if is_new_file:
                # Write header for new file
                f.write(f"# {self.experiment_name} - {self.date_str}\n\n")
                f.write(f"Log of {self.experiment_name} experiments.\n\n")
                f.write("---\n\n")

            # Write run entry
            f.write(f"## Run at {metadata['timestamp']}\n\n")

            # Parameters
            f.write("### Parameters\n")
            f.write("```json\n")
            params = self.config.get("parameters", self.config.get("params", {}))
            json.dump(params, f, indent=2)
            f.write("\n```\n\n")

            # Results summary
            if results:
                f.write("### Results\n")
                for key, value in results.items():
                    if key == "error":
                        f.write(f"**Error:** {value}\n\n")
                    elif isinstance(value, (int, float)):
                        if isinstance(value, float):
                            f.write(f"- **{key}:** {value:.6f}\n")
                        else:
                            f.write(f"- **{key}:** {value}\n")
                    elif isinstance(value, np.ndarray):
                        f.write(f"- **{key}:** array with shape {value.shape}\n")
                    elif isinstance(value, dict) and "value" in value:
                        # Handle KCBSResult-like objects
                        f.write(f"- **{key}:** {value.get('value', 'N/A')}\n")
                f.write("\n")

            # Performance
            if metadata["runtime_seconds"] is not None:
                f.write(f"**Runtime:** {metadata['runtime_seconds']:.2f} seconds\n\n")

            # Output files
            f.write("### Output Files\n")
            if plot_saved:
                f.write(f"- Plot: `{self.plot_path.name}`\n")
                # Optionally embed the plot in markdown
                if (
                    self.config.get("embed_plots_in_log", False)
                    and self.plot_path.exists()
                ):
                    f.write(
                        f"\n![{self.experiment_name}](plots/{self.plot_path.name})\n"
                    )
            f.write(f"- Data: `{self.data_path.name}`\n")

            # Git info
            if metadata["git"]:
                f.write(
                    f"\n**Git:** {metadata['git'].get('branch', 'unknown')}@{metadata['git'].get('commit', 'unknown')}"
                )
                if not metadata["git"].get("clean", True):
                    f.write(" (uncommitted changes)")
                f.write("\n")

            f.write("\n---\n\n")

        # Write a manifest.json for this run
        try:
            from src.runtime import run_manifest as _run_manifest
            extras = {
                "report": str(self.log_path),
                "experiment": self.experiment_name,
                "datetime_str": self.datetime_str,
            }
            if plot_saved:
                extras["plot"] = str(self.plot_path)
            extras["data"] = str(self.data_path)
            _run_manifest(self.experiment_dir, **extras)
        except Exception:
            pass

    def save_data(self, **arrays) -> None:
        """Save numerical data as compressed npz file."""
        if not self.config.get("save_data", True):
            return

        # Add parameters and metadata to the saved data
        save_dict = dict(arrays)
        save_dict["_parameters"] = json.dumps(self.config.get("parameters", {}))
        save_dict["_metadata"] = json.dumps(self.collect_metadata())
        save_dict["_timestamp"] = self.datetime_str

        np.savez_compressed(self.data_path, **save_dict)

        if self.config.get("verbose", False):
            print(f"Saved data: {self.data_path}")

    def save_plot(self, fig=None, name: Optional[str] = None) -> bool:
        """
        Save matplotlib figure with timestamp.

        Args:
            fig: Matplotlib figure or None for current figure
            name: Optional name override (default uses experiment name)

        Returns:
            True if plot was saved, False otherwise
        """
        if not self.config.get("save_plots", True) or not HAS_MATPLOTLIB:
            return False

        if plt is None:
            return False

        if fig is None:
            fig = plt.gcf()

        # Use custom name if provided, otherwise use standard path
        if name:
            plot_path = self.plots_dir / f"{name}_{self.datetime_str}.png"
        else:
            plot_path = self.plot_path

        # Save the plot
        fig.savefig(plot_path, dpi=200, bbox_inches="tight")
        plt.close(fig)

        if self.config.get("verbose", False):
            print(f"Saved plot: {plot_path}")

        return True

    def run(self, experiment_func: Callable) -> Dict[str, Any]:
        """
        Run the experiment with unified output management.

        Args:
            experiment_func: Function that takes config parameters and returns results dict

        Returns:
            Results dictionary from the experiment
        """
        self.start_time = time.time()

        if self.config.get("verbose", False):
            print(f"\nRunning {self.experiment_name}")
            print(f"Output directory: {self.experiment_dir}")
            print(f"Log file: {self.log_path.name}")

        results: Dict[str, Any] = {}
        plot_saved = False

        try:
            # Pass parameters to experiment function
            # Support both 'parameters' and 'params' keys for backward compatibility
            params = self.config.get("parameters", self.config.get("params", {}))
            results = experiment_func(**params)

            # Ensure results is a dict
            if results is None:
                results = {}
            elif not isinstance(results, dict):
                results = {"result": results}

            # Save data if numerical arrays are in results
            data_arrays = {
                k: v for k, v in results.items() if isinstance(v, np.ndarray)
            }
            if data_arrays:
                self.save_data(**data_arrays)

            # Check if a plot exists to save
            if plt and plt.get_fignums():
                plot_saved = self.save_plot()

        except Exception as e:
            # Save error information
            self.metadata["error"] = str(e)
            results = {"error": str(e)}
            raise
        finally:
            self.end_time = time.time()

            # Append to log
            self.append_to_log(results, plot_saved)

        if self.config.get("verbose", False):
            if self.end_time is not None and self.start_time is not None:
                runtime = self.end_time - self.start_time
                print(f"Completed in {runtime:.2f} seconds")
            print(f"\nResults saved to: {self.experiment_dir}")
            print(f"Log file updated: {self.log_path.name}")

        return results


def create_unified_runner(
    experiment_name: str, config: Dict[str, Any]
) -> UnifiedExperimentRunner:
    """
    Factory function to create a unified runner.

    Args:
        experiment_name: Name of the experiment
        config: Configuration dictionary

    Returns:
        Configured UnifiedExperimentRunner instance
    """
    return UnifiedExperimentRunner(experiment_name, config)
