#!/usr/bin/env bash
set -euo pipefail

# Safely update a git-installed tach plugin in place.
# User configuration (~/.hermes/config.yaml) and JSONL logs
# (~/.hermes/plugin-data/tach/) live outside the plugin directory and are never touched.

PLUGIN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HERMES_HOME="${HERMES_HOME:-$HOME/.hermes}"

if [ ! -d "$PLUGIN_DIR/.git" ]; then
  echo "Error: $PLUGIN_DIR is not a git checkout." >&2
  echo "If installed via the Hermes catalog, run: hermes plugins update tach" >&2
  echo "If installed via pip, run: pip install --upgrade hermes-plugin-tach" >&2
  exit 1
fi

if [ -n "$(git -C "$PLUGIN_DIR" status --porcelain)" ]; then
  echo "Error: local uncommitted changes detected in $PLUGIN_DIR." >&2
  echo "Commit, stash, or revert changes before updating." >&2
  exit 1
fi

read_version() {
  grep -E '^version:' "$PLUGIN_DIR/plugin.yaml" | head -n 1 | sed -E 's/^version:[[:space:]]*"?([^"]+)"?.*/\1/'
}

OLD_VERSION="$(read_version)"
echo "Updating tach in $PLUGIN_DIR (current: v${OLD_VERSION})..."

git -C "$PLUGIN_DIR" fetch --tags --prune
git -C "$PLUGIN_DIR" pull --ff-only

NEW_VERSION="$(read_version)"
echo "Updated tach: v${OLD_VERSION} -> v${NEW_VERSION}"
echo "External config ($HERMES_HOME/config.yaml) and data ($HERMES_HOME/plugin-data/tach/) were preserved."
echo "Restart Hermes Agent to load the updated plugin."
