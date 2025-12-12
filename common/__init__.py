"""
Common utilities shared by server and client.

Lightweight helpers:
- fed: Federated averaging utilities
- serial: JSON (de)serialization helpers for numpy types
- config: Shared configuration constants
"""

from .fed import fedavg  # re-export for convenience

__all__ = ["fedavg"]


