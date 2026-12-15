#!/usr/bin/env bash
# Synthetic mechanisms and time series, without the robot or its recordings.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools/p30w_motion/tests"
"${PYTHON:-python3}" -B -c 'import mujoco; print("MuJoCo", mujoco.__version__)'
exec "${PYTHON:-python3}" -B -m unittest test_command_dynamics test_calibration_fit test_calibration_refined test_calibration_sources
