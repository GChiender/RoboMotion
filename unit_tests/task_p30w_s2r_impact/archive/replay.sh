#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
d="$PWD/unit_tests/task_p30w_s2r_impact/archive"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
"$py" -B -m unittest discover -v -s "$d"
"$py" -B -m unittest discover -v -s "$PWD/unit_tests/task_p30w_s2r_100859/backup" -p test_archive.py
