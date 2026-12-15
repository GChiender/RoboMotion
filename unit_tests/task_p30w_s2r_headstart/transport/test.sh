#!/usr/bin/env bash
set -euo pipefail
taskset -pc 28,29 $$ >/dev/null
export CUDA_VISIBLE_DEVICES="" MUJOCO_GL=disable
cd "$(dirname "$0")/../../.."
t="$PWD/unit_tests/task_p30w_s2r_headstart/transport"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
envname=isaaclab
if [[ "$1" == regression ]];then envname=p30-sim2sim;fi
/usr/bin/python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root "$t" --task transport --phase "$1" -- "$HOME/miniconda3/envs/$envname/bin/python" -B -m unittest discover -v -s "${2:-$t}"
