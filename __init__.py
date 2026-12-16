"""Hermes Agent directory-plugin entry point for tach.

When Hermes loads this repository directly from ``~/.hermes/plugins/tach/``,
it imports this module and invokes ``register(ctx)``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_ROOT = str(Path(__file__).resolve().parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from tach import PLUGIN_VERSION, TachConfig, TachPlugin, TurnMetrics, register as _register

__version__ = PLUGIN_VERSION


def register(ctx: Any, **kwargs: Any) -> TachPlugin:
    """Register the tach plugin with Hermes Agent."""
    return _register(ctx, **kwargs)


__all__ = ["__version__", "TachConfig", "TachPlugin", "TurnMetrics", "register"]
