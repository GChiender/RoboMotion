#!/usr/bin/env bash
set -euo pipefail
taskset -pc 24,25 $$ >/dev/null
cd "$(dirname "$0")/../../.."
t="$PWD/unit_tests/task_p30w_s2r_headstart/patch"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
if [[ -f "$t/SHA256SUMS" ]]; then sha256sum --quiet -c "$t/SHA256SUMS";fi
if [[ ${1:-verify} == verify ]];then
    "$py" -Bm unittest discover -s "$t" -v
    "$py" -Bm unittest discover -s "$PWD/unit_tests/task_p30w_s2r_split/rear" -p test_rear.py -v
fi
"$py" -Bum s2r_headstart.patch_verify "${1:-verify}"
