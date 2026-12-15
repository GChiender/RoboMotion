#!/usr/bin/env bash
# Local mocks, test addresses, and temporary files only.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools/p30w_motion/tests"
exec "${PYTHON:-python3}" -B -m unittest test_tunnel test_capture
