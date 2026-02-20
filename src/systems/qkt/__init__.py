"""
Quantum Kicked Top (QKT) system implementation.

This module provides the quantum kicked top model, which simulates
chaotic classical dynamics in quantum systems through periodic kicking.
"""

from __future__ import annotations

from .unitary import U_qkt

__all__ = ["U_qkt", "find_order_qkt", "order_from_unitary"]

# Lazy import to avoid pre-importing 'order' when running
# `python -m src.systems.qkt.order`, which can trigger a runpy warning.


def __getattr__(name: str):  # PEP 562
    if name in {"find_order_qkt", "order_from_unitary"}:
        from . import order as _order

        return getattr(_order, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
