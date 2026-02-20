#!/usr/bin/env python3
"""
Unified experiment runner that executes experiments from config files.

Accompanies the paper: Srivastava & Ghose (arXiv:2503.13886).

Usage:
    python run.py config.json
    python run.py config.yaml
    python run.py config.json --workers 4 --seed 123

Examples:
    python run.py configs/K_std.yaml
    python run.py configs/average_contour.json --workers 8
    python run.py configs/temporal_std_hybrid_chaos.yaml

Config file structure:
    {
        "name": "experiment_name",       # Required: name of the experiment
        "workers": 4,                    # Optional: number of parallel workers (null for auto)
        "output_dir": "results",         # Optional: base output directory
        "seed": 42,                      # Optional: random seed
        "save_plots": true,              # Optional: save plots
        "save_data": true,               # Optional: save data
        "verbose": false,                # Optional: verbose output
        "parameters": {                  # Experiment-specific parameters
            "param1": value1,
            "param2": value2
        }
    }
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, Any, Optional

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

try:
    import yaml

    HAS_YAML = True
except ImportError:
    yaml = None
    HAS_YAML = False

from src.experiments import EXPERIMENT_REGISTRY
from src.config import RunConfig
from src.run_context import create_run_context

# Import the unified runtime
from src.runtime_unified import UnifiedExperimentRunner, create_unified_runner


def load_config_file(config_path: Path) -> Dict[str, Any]:
    """Load configuration from JSON or YAML file."""
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        if config_path.suffix in [".yaml", ".yml"]:
            if not HAS_YAML or yaml is None:
                raise ImportError(
                    "YAML support requires PyYAML. Install with: pip install pyyaml"
                )
            return yaml.safe_load(f)
        elif config_path.suffix == ".json":
            return json.load(f)
        else:
            raise ValueError(
                f"Unsupported config format: {config_path.suffix}. Use .json or .yaml"
            )


def validate_config(config: Dict[str, Any]) -> None:
    """Validate that required config fields are present."""
    if "name" not in config:
        raise ValueError("Config must contain 'name' field specifying the experiment")

    if config["name"] not in EXPERIMENT_REGISTRY:
        available = ", ".join(sorted(EXPERIMENT_REGISTRY.keys()))
        raise ValueError(
            f"Unknown experiment '{config['name']}'. Available: {available}"
        )


def setup_parallelization(workers: Optional[int], force_serial: bool = False) -> None:
    """Configure parallelization via environment variables."""
    if force_serial:
        os.environ["CONTEXTUALITY_MODE"] = "serial"
        print("Parallelization: Forced serial execution")
    elif workers is not None:
        os.environ["CONTEXTUALITY_WORKERS"] = str(workers)
        if workers == 1:
            print("Parallelization: Serial (1 worker)")
        elif workers == 0:
            print("Parallelization: Auto-detect workers")
        elif workers == -1:
            print("Parallelization: All available cores minus one")
        else:
            print(f"Parallelization: {workers} workers")
    else:
        # Check if already set in environment
        env_workers = os.environ.get("CONTEXTUALITY_WORKERS")
        if env_workers:
            print(f"Parallelization: Using environment setting ({env_workers} workers)")
        else:
            print("Parallelization: Default (auto-detect)")


def run_experiment_from_config(
    config: Dict[str, Any], cli_overrides: Dict[str, Any]
) -> None:
    """Run an experiment using the unified config structure."""
    # Extract experiment name
    experiment_name = config["name"]

    # Merge CLI overrides into config
    for key, value in cli_overrides.items():
        if value is not None:
            if key in [
                "workers",
                "output_dir",
                "seed",
                "verbose",
                "save_plots",
                "save_data",
            ]:
                config[key] = value
            elif key not in ["config_file", "serial"]:  # Don't add these as params
                # Add to parameters/params (check which one exists)
                param_key = "parameters" if "parameters" in config else "params"
                config.setdefault(param_key, {})[key] = value

    # If present, merge per-experiment defaults from `experiment_params.<name>`
    # into the active parameters mapping, without overriding explicit values
    # from the top-level `parameters` block or CLI overrides.
    if isinstance(config.get("experiment_params"), dict):
        experiment_templates = config["experiment_params"]
        template = experiment_templates.get(experiment_name)
        if isinstance(template, dict):
            param_key = "parameters" if "parameters" in config else "params"
            params = config.setdefault(param_key, {})
            for key, value in template.items():
                if key not in params:
                    params[key] = value

    # Setup parallelization
    workers = config.get("workers")
    setup_parallelization(workers, force_serial=cli_overrides.get("serial", False))

    # Get the experiment function
    experiment_func = EXPERIMENT_REGISTRY.get(experiment_name)
    if experiment_func is None:
        raise ValueError(f"Experiment '{experiment_name}' not found in registry")

    print(f"\n{'=' * 60}")
    print(f"Running experiment: {experiment_name}")
    print(f"{'=' * 60}")

    if config.get("verbose", False):
        print(f"Config file: {cli_overrides.get('config_file', 'inline')}")
        print(f"Output directory: {config.get('output_dir', 'results')}")
        if config.get("seed") is not None:
            print(f"Random seed: {config['seed']}")
        print(f"Parameters:")
        # Support both 'parameters' and 'params' keys
        params = config.get("parameters", config.get("params", {}))
        for key, value in params.items():
            print(f"  {key}: {value}")
        print(f"{'=' * 60}\n")

    start_time = time.time()

    # Create unified output directory structure
    from pathlib import Path
    from datetime import datetime

    base_output = Path(config.get("output_dir", "results"))
    date_str = datetime.now().strftime("%Y-%m-%d")
    date_dir = base_output / date_str
    experiment_dir = date_dir / experiment_name

    # Create directories
    for d in [
        date_dir,
        experiment_dir,
        experiment_dir / "plots",
        experiment_dir / "data",
    ]:
        d.mkdir(parents=True, exist_ok=True)

    # Create unified runner
    runner = create_unified_runner(experiment_name, config)

    try:
        # Run using the wrapper that converts to RunConfig for backward compatibility
        def run_wrapper(**passed_params):
            # Use the params from config file, not the empty ones passed
            actual_params = config.get("parameters", config.get("params", {}))

            # Pass the unified output directory to the experiment
            run_config = RunConfig(
                experiment=experiment_name,
                seed=config.get("seed", 0),
                n_points=actual_params.get("n_points", 10),
                n_trials=actual_params.get("n_trials", 3),
                output=str(experiment_dir),  # Use unified structure
                params=actual_params,
            )

            ctx = create_run_context(run_config)

            # Run the experiment
            experiment_func(run_config, ctx)

            return {
                "experiment": experiment_name,
                "parameters": actual_params,
                "output_dir": str(experiment_dir),
            }

        results = runner.run(run_wrapper)

        elapsed = time.time() - start_time

        print(f"\n{'=' * 60}")
        print(f"Experiment completed successfully")
        print(f"Time elapsed: {elapsed:.2f} seconds")
        print(f"Output saved to: {experiment_dir}")
        print(f"{'=' * 60}\n")

    except Exception as e:
        elapsed = time.time() - start_time
        print(f"\n{'=' * 60}")
        print(f"Experiment failed after {elapsed:.2f} seconds")
        print(f"Error: {e}")
        print(f"{'=' * 60}\n")
        if config.get("verbose", False):
            import traceback

            traceback.print_exc()
        sys.exit(1)


def list_available_experiments() -> None:
    """List all available experiments with descriptions."""
    print("\n" + "=" * 60)
    print("Available Experiments")
    print("=" * 60)

    descriptions = {
        "average_contour": "Contour plot of time-averaged KCBS violations over (theta, phi)",
        "classical_lyapunov_contour": "Contour of classical Lyapunov exponent over (theta, phi)",
        "classical_phase_space": "Classical kicked-top phase space trajectories",
        "chaos_contextuality_std": "K_std = R_decay * std(beta') chaos-contextuality metric contour",
        "kcbs_vs_kappa": "KCBS contextuality metric vs kick strength kappa",
        "temporal_std_hybrid_chaos": "K_hybrid = K_std * (1 - regularity) hybrid chaos metric contour",
    }

    for name in sorted(EXPERIMENT_REGISTRY.keys()):
        desc = descriptions.get(name, "No description available")
        print(f"\n{name}")
        print(f"  {desc}")

    print("\n" + "=" * 60)
    print("\nExample usage:")
    print("  python run.py configs/K_std.yaml")
    print("  python run.py configs/average_contour.json --workers 4")
    print()


def create_parser() -> argparse.ArgumentParser:
    """Create command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Experiment runner for Contextuality and Chaos (arXiv:2503.13886)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py configs/K_std.yaml              # K_std contour (Fig. 2)
  python run.py configs/average_contour.json    # Average contour (Fig. 3)
  python run.py configs/temporal_std_hybrid_chaos.yaml  # K_hybrid contour
  python run.py --list                          # List available experiments

Config file must specify the experiment name:
  {
    "name": "chaos_contextuality_std",
    "parameters": { "p": 0.5, "k": 2.5, ... }
  }
        """,
    )

    # Main config file argument
    parser.add_argument(
        "config", nargs="?", help="Path to configuration file (JSON or YAML)"
    )

    # Utility options
    parser.add_argument(
        "--list", action="store_true", help="List available experiments"
    )

    parser.add_argument(
        "--example", metavar="EXPERIMENT", help="Show example config for an experiment"
    )

    # Override options
    parser.add_argument(
        "--workers", type=int, help="Number of parallel workers (overrides config)"
    )

    parser.add_argument(
        "--serial",
        action="store_true",
        help="Force serial execution (no parallelization)",
    )

    parser.add_argument("--seed", type=int, help="Random seed (overrides config)")

    parser.add_argument("--output-dir", help="Output directory (overrides config)")

    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")

    parser.add_argument(
        "--no-plots", action="store_true", help="Disable plot generation"
    )

    parser.add_argument("--no-data", action="store_true", help="Disable data saving")

    return parser


def show_example_config(experiment_name: str) -> None:
    """Show an example configuration for the specified experiment."""
    if experiment_name not in EXPERIMENT_REGISTRY:
        print(f"Error: Unknown experiment '{experiment_name}'")
        list_available_experiments()
        sys.exit(1)

    examples = {
        "average_contour": {
            "name": "average_contour",
            "output_dir": "results",
            "workers": None,
            "seed": 42,
            "parameters": {
                "p": 0.5,
                "k": 2.3,
                "n_iterations": 100,
                "resolution": 100,
                "warm_start": False,
                "tol": 0.01,
            },
        },
        "classical_phase_space": {
            "name": "classical_phase_space",
            "output_dir": "results",
            "seed": 42,
            "parameters": {
                "p": 0.5,
                "k": 2.5,
                "n_iterations": 300,
                "grid_size": 20,
            },
        },
        "classical_lyapunov_contour": {
            "name": "classical_lyapunov_contour",
            "output_dir": "results",
            "seed": 42,
            "parameters": {
                "p": 0.7,
                "k": 2.5,
                "n_iterations": 500,
                "transient": 100,
                "resolution": 200,
                "eps": 1e-8,
            },
        },
        "chaos_contextuality_std": {
            "name": "chaos_contextuality_std",
            "output_dir": "results",
            "seed": 42,
            "parameters": {
                "p": 0.5,
                "k": 2.5,
                "n_iterations": 100,
                "resolution": 500,
                "n_trials": 3,
                "warm_start": False,
                "tol": 0.01,
                "workers": -1,
            },
        },
        "kcbs_vs_kappa": {
            "name": "kcbs_vs_kappa",
            "output_dir": "results",
            "seed": 123,
            "params": {
                "p": 0.5,
                "kmin": 0.1,
                "kmax": 4,
                "Nk": 100,
                "steps": 100,
                "tol": 0.01,
                "sampling_method": "haar",
                "n_samples": 500,
                "mode": "soft_binary",
                "soft_width": 0.05,
                "kcbs_trials": 3,
            },
        },
        "temporal_std_hybrid_chaos": {
            "name": "temporal_std_hybrid_chaos",
            "output_dir": "results",
            "seed": 42,
            "parameters": {
                "p": 0.5,
                "k": 2.5,
                "n_iterations": 100,
                "resolution": 200,
                "n_trials": 3,
                "warm_start": False,
                "tol": 0.01,
                "workers": -1,
            },
        },
    }

    # Fallback for any experiment not listed
    if experiment_name not in examples:
        examples[experiment_name] = {
            "name": experiment_name,
            "output_dir": "results",
            "seed": 42,
            "parameters": {},
        }

    example = examples.get(experiment_name)

    print(f"\nExample configuration for '{experiment_name}':")
    print("=" * 60)
    print(json.dumps(example, indent=2))
    print("=" * 60)
    print(f"\nSave this to a file (e.g., my_{experiment_name}.json) and run:")
    print(f"  python run.py my_{experiment_name}.json")
    print()


def main():
    """Main entry point."""
    parser = create_parser()
    args = parser.parse_args()

    # Handle utility commands
    if args.list:
        list_available_experiments()
        return

    if args.example:
        show_example_config(args.example)
        return

    # Require config file for running experiments
    if not args.config:
        parser.error(
            "Config file required. Use --list to see available experiments or --example to see config format."
        )

    # Load config file
    config_path = Path(args.config)
    try:
        config = load_config_file(config_path)
    except Exception as e:
        print(f"Error loading config file: {e}")
        sys.exit(1)

    # Validate config
    try:
        validate_config(config)
    except ValueError as e:
        print(f"Invalid configuration: {e}")
        sys.exit(1)

    # Prepare CLI overrides
    cli_overrides = {
        "config_file": str(config_path),
        "workers": args.workers,
        "serial": args.serial,
        "seed": args.seed,
        "output_dir": args.output_dir,
        "verbose": args.verbose,
        "save_plots": not args.no_plots if args.no_plots else None,
        "save_data": not args.no_data if args.no_data else None,
    }

    # Run the experiment
    run_experiment_from_config(config, cli_overrides)


if __name__ == "__main__":
    main()
