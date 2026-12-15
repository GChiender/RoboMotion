#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
v="$PWD/unit_tests/task_p30w_s2r_waitstation/load"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MUJOCO_GL=egl
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
[[ ${1:-verify} == verify && $# -le 1 ]] || exit 2
sha256sum --quiet -c "$v/SHA256SUMS"
"$py" -B -m unittest discover -v -s "$v"
tmp=$(mktemp -d "$v/.replay.XXXXXXXX")
trap 'rm -r -- "$tmp"' EXIT
"$py" -Bu -m s2r_waitstation.load_trace "$tmp/raw" 4
"$py" -B -m s2r_waitstation.load_score "$tmp/raw" "$tmp/score"
diff -qr -x 报告.md "$v/正式" "$tmp/score"
echo "MATCH load 28 trials / 12 historical predictions / 536 wheel windows"
