#!/usr/bin/env bash
# Only pure checks and local fakes. Do not auto-discover hardware or archive tests.
set -euo pipefail
cd "$(dirname "$0")/.."
c="$PWD/unit_tests/task_p30w_sim_console"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/Tools/p30w_motion:$c:$c/turn:$c/radius:$PWD/unit_tests/task_p30w_auto_actions"
exec "${PYTHON:-python3}" -B -m unittest test_control test_export test_turn test_radius test_speed test_drive test_turn_control
