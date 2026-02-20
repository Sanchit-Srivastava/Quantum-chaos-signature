"""Pytest configuration for Contextuality and Chaos tests."""

import os
from pathlib import Path
import pytest

# Set default environment for tests
os.environ.setdefault("CONTEXTUALITY_CACHE", "1")
os.environ.setdefault(
    "CONTEXTUALITY_WORKERS", "1"
)  # Serial by default for deterministic tests


@pytest.fixture(autouse=True)
def override_results_dir(tmp_path):
    """Ensure each test writes results into its own temporary directory."""
    original = os.environ.get("CONTEXTUALITY_RESULTS_DIR")
    os.environ["CONTEXTUALITY_RESULTS_DIR"] = str(tmp_path)
    try:
        yield
    finally:
        if original is not None:
            os.environ["CONTEXTUALITY_RESULTS_DIR"] = original
        else:
            os.environ.pop("CONTEXTUALITY_RESULTS_DIR", None)


@pytest.fixture(autouse=True)
def reset_config_before_test():
    """Reset configuration before each test to ensure clean state."""
    from src.config_env import reset_config

    reset_config()
    yield
    # Clean up after test
    reset_config()
