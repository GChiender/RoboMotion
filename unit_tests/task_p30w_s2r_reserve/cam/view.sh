#!/bin/bash
set -euo pipefail
base=$(realpath "$(dirname "$0")")
cache=$(mktemp -d "$base/browser.XXXXXXXX")
export TMPDIR="$cache" XDG_CACHE_HOME="$cache" XDG_CONFIG_HOME="$cache" MS_PLAYWRIGHT_BROWSERS_PATH="$HOME/.cache/ms-playwright" PLAYWRIGHT_BROWSERS_PATH="$HOME/.cache/ms-playwright"
node "$base/check_view.cjs" "${1:-$base/姿态对照.html}"
