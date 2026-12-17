"""Hermes Agent directory-plugin entry point for velo.

When Hermes loads this repository directly from ``~/.hermes/plugins/velo/``,
it imports this module and invokes ``register(ctx)``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_ROOT = str(Path(__file__).resolve().parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from velo import PLUGIN_VERSION, TurnMetrics, VeloConfig, VeloPlugin, register as _register

__version__ = PLUGIN_VERSION


def register(ctx: Any, **kwargs: Any) -> VeloPlugin:
    """Register the velo plugin with Hermes Agent."""
    return _register(ctx, **kwargs)


__all__ = ["__version__", "VeloConfig", "VeloPlugin", "TurnMetrics", "register"]
