"""
Central runtime configuration for Contextuality and Chaos project.

This module provides a unified configuration system for controlling:
- Parallelization (number of workers)
- Caching (enable/disable)
- Execution modes (serial, fast, debug, custom)
- Verbosity and debugging

All environment variables are centralized here for clarity and maintainability.
"""

from __future__ import annotations

import os
import multiprocessing
from dataclasses import dataclass
from typing import Optional, Literal

# Mode definitions
MODE_SERIAL = "serial"  # Single-threaded, caching enabled
MODE_FAST = "fast"  # Max parallelization, caching enabled
MODE_DEBUG = "debug"  # Single-threaded, no caching, verbose
MODE_CUSTOM = "custom"  # Use individual environment variables

# Environment variable names
ENV_MODE = "CONTEXTUALITY_MODE"
ENV_WORKERS = "CONTEXTUALITY_WORKERS"
ENV_CACHE = "CONTEXTUALITY_CACHE"
ENV_VERBOSE = "CONTEXTUALITY_VERBOSE"
ENV_BATCH = "CONTEXTUALITY_BATCH"

# Legacy environment variable support
LEGACY_ENV_VARS = [ENV_WORKERS, ENV_CACHE, ENV_BATCH]


@dataclass(frozen=True)
class RuntimeConfig:
    """
    Runtime configuration for the project.

    Attributes:
        workers: Number of parallel workers (0=auto-detect, 1=serial, >1=parallel)
        cache_enabled: Whether to enable caching for expensive computations
        verbose: Whether to enable verbose output
        batch_size: Batch size for tiled operations
        mode: The configuration mode used (serial/fast/debug/custom)
    """

    workers: int
    cache_enabled: bool
    verbose: bool
    batch_size: int
    mode: str

    @property
    def is_serial(self) -> bool:
        """Check if running in serial mode (single worker)."""
        return self.workers == 1

    @property
    def is_parallel(self) -> bool:
        """Check if running in parallel mode (multiple workers)."""
        return self.workers > 1

    def __str__(self) -> str:
        """Human-readable representation."""
        return (
            f"RuntimeConfig(mode={self.mode}, workers={self.workers}, "
            f"cache={'on' if self.cache_enabled else 'off'}, "
            f"verbose={'on' if self.verbose else 'off'})"
        )


# Global configuration instance (lazy-loaded)
_CONFIG: Optional[RuntimeConfig] = None


def get_config() -> RuntimeConfig:
    """
    Get the current runtime configuration.

    This function returns a singleton configuration object that is
    initialized once from environment variables.

    Returns:
        RuntimeConfig instance with current settings

    Example:
        >>> config = get_config()
        >>> if config.is_parallel:
        ...     print(f"Running with {config.workers} workers")
    """
    global _CONFIG
    if _CONFIG is None:
        _CONFIG = _load_config()
    return _CONFIG


def reset_config() -> None:
    """
    Reset the configuration (forces reload from environment).

    This is mainly useful for testing or when environment variables change.
    """
    global _CONFIG
    _CONFIG = None


def _load_config() -> RuntimeConfig:
    """
    Load configuration from environment variables.

    Priority order:
    1. CONTEXTUALITY_MODE (if set, defines preset configurations)
    2. Individual variables (CONTEXTUALITY_WORKERS, CONTEXTUALITY_CACHE, etc.)
    3. Default values
    """
    mode = os.environ.get(ENV_MODE, "").lower()

    if mode == MODE_SERIAL:
        # Serial mode: single-threaded with caching
        return RuntimeConfig(
            workers=1,
            cache_enabled=True,
            verbose=False,
            batch_size=1024,
            mode=MODE_SERIAL,
        )

    elif mode == MODE_FAST:
        # Fast mode: maximum parallelization with caching
        workers = multiprocessing.cpu_count()
        return RuntimeConfig(
            workers=workers,
            cache_enabled=True,
            verbose=False,
            batch_size=1024,
            mode=MODE_FAST,
        )

    elif mode == MODE_DEBUG:
        # Debug mode: serial execution, no caching, verbose output
        return RuntimeConfig(
            workers=1,
            cache_enabled=False,
            verbose=True,
            batch_size=64,  # Smaller batches for debugging
            mode=MODE_DEBUG,
        )

    else:
        # Custom mode: read individual environment variables
        # Workers
        workers_str = os.environ.get(ENV_WORKERS, "0")
        try:
            workers = int(workers_str)
            if workers == 0:
                workers = multiprocessing.cpu_count()
            elif workers < 0:
                workers = 1
        except ValueError:
            workers = 1

        # Cache
        cache_str = os.environ.get(ENV_CACHE, "1")
        cache_enabled = cache_str not in ("0", "false", "False", "FALSE", "off", "OFF")

        # Verbose
        verbose_str = os.environ.get(ENV_VERBOSE, "0")
        verbose = verbose_str in ("1", "true", "True", "TRUE", "on", "ON")

        # Batch size
        batch_str = os.environ.get(ENV_BATCH, "1024")
        try:
            batch_size = max(1, int(batch_str))
        except ValueError:
            batch_size = 1024

        return RuntimeConfig(
            workers=workers,
            cache_enabled=cache_enabled,
            verbose=verbose,
            batch_size=batch_size,
            mode=MODE_CUSTOM,
        )


def set_mode(mode: Literal["serial", "fast", "debug"]) -> None:
    """
    Set the runtime mode programmatically.

    This updates the environment variable and resets the configuration.

    Args:
        mode: One of "serial", "fast", or "debug"

    Example:
        >>> set_mode("debug")
        >>> config = get_config()
        >>> assert config.mode == "debug"
        >>> assert not config.cache_enabled
    """
    if mode not in (MODE_SERIAL, MODE_FAST, MODE_DEBUG):
        raise ValueError(f"Invalid mode: {mode}. Must be one of: serial, fast, debug")

    os.environ[ENV_MODE] = mode
    reset_config()


def set_workers(n: int) -> None:
    """
    Set the number of workers programmatically.

    Args:
        n: Number of workers (0 for auto-detect, 1 for serial, >1 for parallel)

    Example:
        >>> set_workers(4)
        >>> config = get_config()
        >>> assert config.workers == 4
    """
    os.environ[ENV_WORKERS] = str(n)
    if ENV_MODE in os.environ:
        del os.environ[ENV_MODE]  # Clear mode to use custom
    reset_config()


def set_cache(enabled: bool) -> None:
    """
    Enable or disable caching programmatically.

    Args:
        enabled: Whether to enable caching

    Example:
        >>> set_cache(False)
        >>> config = get_config()
        >>> assert not config.cache_enabled
    """
    os.environ[ENV_CACHE] = "1" if enabled else "0"
    if ENV_MODE in os.environ:
        del os.environ[ENV_MODE]  # Clear mode to use custom
    reset_config()


def print_config() -> None:
    """
    Print the current configuration to stdout.

    Useful for debugging and understanding current settings.
    """
    config = get_config()
    print(f"Contextuality Runtime Configuration:")
    print(f"  Mode: {config.mode}")
    print(
        f"  Workers: {config.workers} {'(serial)' if config.is_serial else '(parallel)'}"
    )
    print(f"  Cache: {'enabled' if config.cache_enabled else 'disabled'}")
    print(f"  Verbose: {'yes' if config.verbose else 'no'}")
    print(f"  Batch size: {config.batch_size}")

    # Show environment variables if in custom mode
    if config.mode == MODE_CUSTOM:
        print(f"\nEnvironment variables:")
        for var in [ENV_MODE, ENV_WORKERS, ENV_CACHE, ENV_VERBOSE, ENV_BATCH]:
            value = os.environ.get(var, "<not set>")
            print(f"  {var}: {value}")


# Convenience exports for backward compatibility
def get_workers() -> int:
    """Get the number of workers from config."""
    return get_config().workers


def is_cache_enabled() -> bool:
    """Check if caching is enabled."""
    return get_config().cache_enabled


def is_verbose() -> bool:
    """Check if verbose mode is enabled."""
    return get_config().verbose


def get_batch_size() -> int:
    """Get the batch size for tiled operations."""
    return get_config().batch_size


__all__ = [
    "RuntimeConfig",
    "get_config",
    "reset_config",
    "set_mode",
    "set_workers",
    "set_cache",
    "print_config",
    "get_workers",
    "is_cache_enabled",
    "is_verbose",
    "get_batch_size",
    # Mode constants
    "MODE_SERIAL",
    "MODE_FAST",
    "MODE_DEBUG",
    "MODE_CUSTOM",
]
