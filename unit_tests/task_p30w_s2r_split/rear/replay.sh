#!/usr/bin/env bash
set -euo pipefail
taskset -pc 28,29 $$ >/dev/null
cd "$(dirname "$0")/../../.."
t="$PWD/unit_tests/task_p30w_s2r_split/rear"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
if [[ -f "$t/SHA256SUMS" ]]; then sha256sum --quiet -c "$t/SHA256SUMS";fi
dest=${1:-verify}
if [[ "$dest" == verify ]];then
    "$py" -Bm unittest discover -s "$t" -v
    "$py" -Bm unittest discover -s "$PWD/unit_tests/task_p30w_s2r_interleave/repeat" -p test_repeat.py -v
else
    mkdir "$dest"
fi
"$py" -Bum s2r_split.rear_run "$dest"
"$py" -Bum s2r_split.rear_sensitivity "$dest"
