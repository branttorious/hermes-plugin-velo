"""tach: Lightweight LLM performance tachometer plugin for Hermes Agent."""

from .config import PLUGIN_NAME, PLUGIN_VERSION, TachConfig, load_config
from .logger import AsyncJsonlWriter
from .metrics import TokenUsage, TurnMetrics, TurnState, compute_turn_metrics
from .plugin import TachPlugin, register

__version__ = PLUGIN_VERSION

__all__ = [
    "PLUGIN_NAME",
    "PLUGIN_VERSION",
    "__version__",
    "AsyncJsonlWriter",
    "TachConfig",
    "TachPlugin",
    "TokenUsage",
    "TurnMetrics",
    "TurnState",
    "compute_turn_metrics",
    "load_config",
    "register",
]
