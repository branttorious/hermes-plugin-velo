"""Configuration loading, upgrade-safe defaults, and external path resolution for velo."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

logger = logging.getLogger(__name__)

PLUGIN_NAME = "velo"
_LEGACY_PLUGIN_NAME = "tach"
PLUGIN_VERSION = "0.3.1"

_ENV_PREFIX = "HERMES_VELO_"
_LEGACY_ENV_PREFIX = "HERMES_TACH_"
_TRUE_STRINGS = frozenset({"1", "true", "yes", "on"})
_FALSE_STRINGS = frozenset({"0", "false", "no", "off"})
_FOOTER_STYLES = frozenset({"rich", "compact", "minimal"})

_CONFIG_KEYS = (
    "enabled",
    "show_footer",
    "footer_style",
    "show_speed_icon",
    "footer_prefix",
    "include_model_in_footer",
    "include_token_breakdown",
    "estimate_tokens_fallback",
    "jsonl_log_enabled",
    "jsonl_log_path",
    "log_queue_maxsize",
)


def _coerce_bool(value: Any, default: bool, key: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in _TRUE_STRINGS:
            return True
        if normalized in _FALSE_STRINGS:
            return False
    logger.warning("velo: invalid boolean for config key %r (%r); using default %r", key, value, default)
    return default


def _coerce_int(value: Any, default: int, key: str, *, min_value: int = 1) -> int:
    if isinstance(value, bool):
        logger.warning("velo: invalid integer for config key %r (%r); using default %r", key, value, default)
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        logger.warning("velo: invalid integer for config key %r (%r); using default %r", key, value, default)
        return default
    if parsed < min_value:
        logger.warning(
            "velo: config key %r=%d below minimum %d; using default %d",
            key,
            parsed,
            min_value,
            default,
        )
        return default
    return parsed


def _coerce_str(value: Any, default: str, key: str) -> str:
    if value is None:
        return default
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, Path)):
        return str(value)
    logger.warning("velo: invalid string for config key %r (%r); using default %r", key, value, default)
    return default


def _coerce_enum(value: Any, allowed: frozenset[str], default: str, key: str) -> str:
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in allowed:
            return normalized
    logger.warning(
        "velo: invalid option for config key %r (%r); expected one of %s, using default %r",
        key,
        value,
        sorted(allowed),
        default,
    )
    return default


@dataclass(frozen=True)
class VeloConfig:
    """Validated, immutable runtime configuration for the velo plugin.

    Missing keys always fall back to defaults and unknown keys are ignored,
    ensuring older user configs continue working seamlessly across upgrades.
    """

    enabled: bool = True
    show_footer: bool = True
    footer_style: str = "rich"
    show_speed_icon: bool = True
    footer_prefix: str = "\n\n"
    include_model_in_footer: bool = True
    include_token_breakdown: bool = False
    estimate_tokens_fallback: bool = True
    jsonl_log_enabled: bool = True
    jsonl_log_path: str = ""
    log_queue_maxsize: int = 1024

    @classmethod
    def from_mapping(
        cls,
        raw: Optional[Mapping[str, Any]] = None,
        *,
        env: Optional[Mapping[str, str]] = None,
    ) -> "VeloConfig":
        """Build a VeloConfig from a partial/legacy mapping and optional env overrides."""
        defaults = cls()
        merged: dict[str, Any] = {}
        if isinstance(raw, Mapping):
            for key in _CONFIG_KEYS:
                if key in raw and raw[key] is not None:
                    merged[key] = raw[key]

        env_map = os.environ if env is None else env
        for key in _CONFIG_KEYS:
            legacy_env_key = f"{_LEGACY_ENV_PREFIX}{key.upper()}"
            if legacy_env_key in env_map and env_map[legacy_env_key] != "":
                merged[key] = env_map[legacy_env_key]
            env_key = f"{_ENV_PREFIX}{key.upper()}"
            if env_key in env_map and env_map[env_key] != "":
                merged[key] = env_map[env_key]

        return cls(
            enabled=_coerce_bool(merged["enabled"], defaults.enabled, "enabled")
            if "enabled" in merged
            else defaults.enabled,
            show_footer=_coerce_bool(merged["show_footer"], defaults.show_footer, "show_footer")
            if "show_footer" in merged
            else defaults.show_footer,
            footer_style=_coerce_enum(
                merged["footer_style"], _FOOTER_STYLES, defaults.footer_style, "footer_style"
            )
            if "footer_style" in merged
            else defaults.footer_style,
            show_speed_icon=_coerce_bool(
                merged["show_speed_icon"], defaults.show_speed_icon, "show_speed_icon"
            )
            if "show_speed_icon" in merged
            else defaults.show_speed_icon,
            footer_prefix=_coerce_str(merged["footer_prefix"], defaults.footer_prefix, "footer_prefix")
            if "footer_prefix" in merged
            else defaults.footer_prefix,
            include_model_in_footer=_coerce_bool(
                merged["include_model_in_footer"],
                defaults.include_model_in_footer,
                "include_model_in_footer",
            )
            if "include_model_in_footer" in merged
            else defaults.include_model_in_footer,
            include_token_breakdown=_coerce_bool(
                merged["include_token_breakdown"],
                defaults.include_token_breakdown,
                "include_token_breakdown",
            )
            if "include_token_breakdown" in merged
            else defaults.include_token_breakdown,
            estimate_tokens_fallback=_coerce_bool(
                merged["estimate_tokens_fallback"],
                defaults.estimate_tokens_fallback,
                "estimate_tokens_fallback",
            )
            if "estimate_tokens_fallback" in merged
            else defaults.estimate_tokens_fallback,
            jsonl_log_enabled=_coerce_bool(
                merged["jsonl_log_enabled"], defaults.jsonl_log_enabled, "jsonl_log_enabled"
            )
            if "jsonl_log_enabled" in merged
            else defaults.jsonl_log_enabled,
            jsonl_log_path=_coerce_str(merged["jsonl_log_path"], defaults.jsonl_log_path, "jsonl_log_path")
            if "jsonl_log_path" in merged
            else defaults.jsonl_log_path,
            log_queue_maxsize=_coerce_int(
                merged["log_queue_maxsize"],
                defaults.log_queue_maxsize,
                "log_queue_maxsize",
                min_value=1,
            )
            if "log_queue_maxsize" in merged
            else defaults.log_queue_maxsize,
        )

    def resolve_jsonl_path(self, data_dir: Path) -> Optional[Path]:
        """Return the resolved JSONL log path, or None if JSONL logging is disabled."""
        if not self.jsonl_log_enabled:
            return None
        raw_path = self.jsonl_log_path.strip()
        if raw_path:
            expanded = os.path.expandvars(os.path.expanduser(raw_path))
            return Path(expanded)
        return data_dir / "metrics.jsonl"


def resolve_hermes_home(
    ctx: Any = None,
    env: Optional[Mapping[str, str]] = None,
) -> Path:
    """Resolve the active Hermes home directory (e.g. ~/.hermes or $HERMES_HOME)."""
    if ctx is not None:
        for attr in ("hermes_home", "home_dir"):
            val = getattr(ctx, attr, None)
            if val:
                return Path(os.path.expanduser(str(val)))
    env_map = os.environ if env is None else env
    hermes_home = env_map.get("HERMES_HOME")
    if hermes_home:
        return Path(os.path.expanduser(hermes_home))
    return Path.home() / ".hermes"


def resolve_plugin_data_dir(
    ctx: Any = None,
    env: Optional[Mapping[str, str]] = None,
) -> Path:
    """Resolve durable, profile-scoped storage outside the plugin code directory.

    Hermes isolates plugin data under ``<HERMES_HOME>/plugin-data/<plugin>/`` so
    plugin updates and reinstalls never overwrite user settings or metrics logs.
    """
    if ctx is not None:
        state = getattr(ctx, "state", None)
        state_data_dir = getattr(state, "data_dir", None) if state is not None else None
        if state_data_dir:
            return Path(os.path.expanduser(str(state_data_dir)))

        ctx_data_dir = getattr(ctx, "data_dir", None)
        if ctx_data_dir:
            return Path(os.path.expanduser(str(ctx_data_dir)))

        data_dir_fn = getattr(ctx, "plugin_data_dir", None)
        if callable(data_dir_fn):
            try:
                resolved = data_dir_fn()
            except TypeError:
                try:
                    resolved = data_dir_fn(PLUGIN_NAME)
                except Exception:
                    resolved = None
            except Exception:
                resolved = None
            if resolved:
                return Path(os.path.expanduser(str(resolved)))

    return resolve_hermes_home(ctx, env=env) / "plugin-data" / PLUGIN_NAME


def _load_yaml_file(path: Path) -> Mapping[str, Any]:
    if not path.is_file():
        return {}
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError:
        logger.debug("velo: PyYAML not installed; skipping YAML config file %s", path)
        return {}
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("velo: failed to parse config file %s: %s", path, exc)
        return {}
    return loaded if isinstance(loaded, Mapping) else {}


def _extract_named_settings(plugins: Mapping[str, Any], name: str) -> dict[str, Any]:
    entries = plugins.get("entries")
    if isinstance(entries, Mapping):
        entry = entries.get(name)
        if isinstance(entry, Mapping):
            settings = entry.get("settings")
            if isinstance(settings, Mapping):
                return dict(settings)

    direct = plugins.get(name)
    if isinstance(direct, Mapping):
        return dict(direct)

    return {}


def _extract_plugin_settings_from_hermes_config(doc: Mapping[str, Any]) -> dict[str, Any]:
    """Extract velo settings from Hermes main config.yaml (with legacy tach fallback)."""
    plugins = doc.get("plugins")
    if not isinstance(plugins, Mapping):
        return {}

    merged = _extract_named_settings(plugins, _LEGACY_PLUGIN_NAME)
    merged.update(_extract_named_settings(plugins, PLUGIN_NAME))
    return merged


def _extract_ctx_config(ctx: Any) -> dict[str, Any]:
    """Read plugin configuration from Hermes PluginContext without coupling to one signature."""
    if ctx is None:
        return {}

    collected: dict[str, Any] = {}

    for attr in ("config", "settings"):
        val = getattr(ctx, attr, None)
        if isinstance(val, Mapping):
            collected.update(val)

    get_config = getattr(ctx, "get_config", None)
    if callable(get_config):
        try:
            full = get_config()
            if isinstance(full, Mapping):
                collected.update(full)
                return collected
        except TypeError:
            pass
        except Exception as exc:
            logger.debug("velo: ctx.get_config() raised %s", exc)

        sentinel = object()
        for key in _CONFIG_KEYS:
            try:
                value = get_config(key, sentinel)
            except TypeError:
                try:
                    value = get_config(key)
                except Exception:
                    continue
            except Exception:
                continue
            if value is not sentinel and value is not None:
                collected[key] = value

    return collected


def load_config(
    ctx: Any = None,
    *,
    env: Optional[Mapping[str, str]] = None,
    overrides: Optional[Mapping[str, Any]] = None,
) -> tuple[VeloConfig, Path]:
    """Load VeloConfig from external Hermes config, PluginContext, and env vars.

    Precedence (lowest to highest):
      1. Built-in defaults
      2. ``<HERMES_HOME>/config.yaml`` (``plugins.entries.velo.settings``; legacy ``tach`` fallback)
      3. ``<data_dir>/config.yaml`` (optional user override file outside repo)
      4. ``ctx.get_config()`` / ``ctx.config``
      5. Explicit ``overrides`` mapping
      6. ``HERMES_VELO_*`` environment variables (legacy ``HERMES_TACH_*`` fallback)
    """
    hermes_home = resolve_hermes_home(ctx, env=env)
    data_dir = resolve_plugin_data_dir(ctx, env=env)

    merged: dict[str, Any] = {}

    hermes_cfg = _load_yaml_file(hermes_home / "config.yaml")
    merged.update(_extract_plugin_settings_from_hermes_config(hermes_cfg))

    standalone_cfg = _load_yaml_file(data_dir / "config.yaml")
    if standalone_cfg:
        merged.update(standalone_cfg)

    merged.update(_extract_ctx_config(ctx))

    if isinstance(overrides, Mapping):
        merged.update(overrides)

    return VeloConfig.from_mapping(merged, env=env), data_dir
