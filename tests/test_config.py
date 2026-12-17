"""Unit tests for configuration defaults, upgrade fallbacks, and external path isolation."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import yaml

from velo.config import (
    PLUGIN_VERSION,
    VeloConfig,
    load_config,
    resolve_plugin_data_dir,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_plugin_yaml_and_code_versions_match_without_buildable_pyproject() -> None:
    manifest = yaml.safe_load((REPO_ROOT / "plugin.yaml").read_text(encoding="utf-8"))
    assert manifest["name"] == "velo"
    assert manifest["version"] == PLUGIN_VERSION

    # Keep velo as a zero-dependency directory plugin without pyproject.toml so
    # Hermes pm never registers duplicate buildable uv workspace members across
    # multiple agents/profiles.
    assert not (REPO_ROOT / "pyproject.toml").exists()

    defaults = VeloConfig()
    for field_spec in manifest["config_schema"]:
        name = field_spec["name"]
        assert hasattr(defaults, name), f"Missing VeloConfig field for plugin.yaml key {name!r}"
        assert getattr(defaults, name) == field_spec["default"]


def test_upgrade_fallback_handles_missing_and_unknown_keys() -> None:
    legacy_config = {
        "show_footer": False,
        "deprecated_legacy_option": "should_be_ignored",
        "future_unknown_flag": True,
    }

    cfg = VeloConfig.from_mapping(legacy_config, env={})

    assert cfg.show_footer is False
    assert cfg.enabled is True
    assert cfg.footer_style == "rich"
    assert cfg.show_speed_icon is True
    assert cfg.footer_prefix == "\n\n"
    assert cfg.include_model_in_footer is True
    assert cfg.include_token_breakdown is False
    assert cfg.estimate_tokens_fallback is True
    assert cfg.jsonl_log_enabled is True
    assert cfg.jsonl_log_path == ""
    assert cfg.log_queue_maxsize == 1024


def test_upgrade_fallback_handles_corrupted_types_gracefully() -> None:
    malformed = {
        "enabled": "not-a-bool",
        "footer_style": "neon-rainbow-invalid",
        "log_queue_maxsize": -50,
        "footer_prefix": ["invalid", "list"],
        "jsonl_log_enabled": "no",
    }

    cfg = VeloConfig.from_mapping(malformed, env={})

    assert cfg.enabled is True
    assert cfg.footer_style == "rich"
    assert cfg.log_queue_maxsize == 1024
    assert cfg.footer_prefix == "\n\n"
    assert cfg.jsonl_log_enabled is False


def test_env_overrides_take_precedence_over_file_and_ctx(tmp_path: Path) -> None:
    hermes_home = tmp_path / "hermes-home"
    hermes_home.mkdir()
    (hermes_home / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "plugins": {
                    "entries": {
                        "velo": {
                            "settings": {
                                "show_footer": True,
                                "jsonl_log_enabled": False,
                                "footer_style": "minimal",
                            }
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    ctx = SimpleNamespace(
        hermes_home=str(hermes_home),
        get_config=lambda: {"show_footer": False},
    )
    env = {
        "HERMES_HOME": str(hermes_home),
        "HERMES_VELO_JSONL_LOG_ENABLED": "true",
        "HERMES_VELO_LOG_QUEUE_MAXSIZE": "256",
    }

    cfg, data_dir = load_config(ctx, env=env)

    assert data_dir == hermes_home / "plugin-data" / "velo"
    assert cfg.footer_style == "minimal"
    assert cfg.show_footer is False
    assert cfg.jsonl_log_enabled is True
    assert cfg.log_queue_maxsize == 256
    assert cfg.resolve_jsonl_path(data_dir) == data_dir / "metrics.jsonl"


def test_legacy_tach_config_migrates_gracefully_with_velo_precedence(tmp_path: Path) -> None:
    hermes_home = tmp_path / "hermes-home"
    hermes_home.mkdir()
    (hermes_home / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "plugins": {
                    "entries": {
                        "tach": {
                            "settings": {
                                "footer_style": "compact",
                                "include_token_breakdown": True,
                            }
                        },
                        "velo": {
                            "settings": {
                                "footer_style": "minimal",
                            }
                        },
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    cfg, _ = load_config(
        SimpleNamespace(hermes_home=str(hermes_home)),
        env={"HERMES_TACH_SHOW_SPEED_ICON": "false"},
    )
    assert cfg.footer_style == "minimal"  # velo overrides legacy tach
    assert cfg.include_token_breakdown is True  # inherited from legacy tach
    assert cfg.show_speed_icon is False  # inherited from legacy HERMES_TACH_* env


def test_plugin_data_dir_stays_outside_plugin_source_repo(tmp_path: Path) -> None:
    custom_data = tmp_path / "profile-a" / "plugin-data" / "velo"
    ctx = SimpleNamespace(state=SimpleNamespace(data_dir=str(custom_data)))

    resolved = resolve_plugin_data_dir(ctx, env={})
    assert resolved == custom_data
    assert REPO_ROOT not in resolved.parents
