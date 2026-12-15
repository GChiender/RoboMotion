#!/usr/bin/env bash
# Rebuild and evaluate the three offline models using a new result directory.
set -euo pipefail
if (( $# != 1 )); then
    echo '用法：复验.sh 新输出目录' >&2
    exit 2
fi
scripts=$(cd -- "$(dirname -- "$0")" && pwd)
old="$scripts/../全轴合成验证"
out=$(realpath -m -- "$1")
mkdir -- "$out"
sim=${P30_SIM_PYTHON:-"$HOME/miniconda3/envs/p30-sim2sim/bin/python"}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$sim" -B "$scripts/make_new_action.py" "$out/新动作"
"$sim" -B "$scripts/experiment.py" fit --train "$old/fixtures/synthetic_train" --baseline "$old/验证/profile.json" --out "$out/profiles"
"$sim" -B "$scripts/experiment.py" score --profiles "$out/profiles" --session "$old/fixtures/synthetic_holdout" --out "$out/results/original"
"$sim" -B "$scripts/experiment.py" score --profiles "$out/profiles" --session "$out/新动作/holdout" --out "$out/results/new"
HIP_RESULT_ROOT="$out/results" /usr/bin/python3 -B "$scripts/test_protocol.py"
/usr/bin/python3 -B "$scripts/compare_results.py" "$out"
/usr/bin/python3 -B "$scripts/plot_comparison.py" "$out"
