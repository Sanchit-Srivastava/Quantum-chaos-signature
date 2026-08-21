"""Deterministic defaults for the fast test suite."""

import os

os.environ.setdefault("CONTEXTUALITY_CACHE", "1")
os.environ.setdefault("CONTEXTUALITY_WORKERS", "1")
