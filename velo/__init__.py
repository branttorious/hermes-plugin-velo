"""velo: Lightweight LLM performance tachometer plugin for Hermes Agent."""

from .config import PLUGIN_NAME, PLUGIN_VERSION, VeloConfig, load_config
from .logger import AsyncJsonlWriter
from .metrics import (
    TokenUsage,
    TurnMetrics,
    TurnState,
    compute_turn_metrics,
    estimate_token_count,
    format_last_report,
    format_summary_report,
    has_velo_footer,
)
from .plugin import VeloPlugin, register

__version__ = PLUGIN_VERSION

__all__ = [
    "PLUGIN_NAME",
    "PLUGIN_VERSION",
    "__version__",
    "AsyncJsonlWriter",
    "VeloConfig",
    "VeloPlugin",
    "TokenUsage",
    "TurnMetrics",
    "TurnState",
    "compute_turn_metrics",
    "estimate_token_count",
    "format_last_report",
    "format_summary_report",
    "has_velo_footer",
    "load_config",
    "register",
]
