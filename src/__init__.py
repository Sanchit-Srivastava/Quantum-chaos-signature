"""
Main package for the Contextuality and Chaos project.

This package provides quantum physics research tools for studying the relationship
between quantum contextuality and classical chaos in the quantum kicked top.

Companion code for:
    Srivastava & Ghose, "Quantum Contextuality and Chaos in the Quantum Kicked Top"
    arXiv:2503.13886
"""

# Auto-load environment variables from a .env file if present
# This makes configuration easier for non-coders; safe no-op if .env is missing
try:
    from dotenv import load_dotenv  # type: ignore

    load_dotenv()  # loads variables from .env into process environment
except Exception:
    # If python-dotenv is not installed or any error occurs, continue silently
    pass
