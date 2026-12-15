#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
t="$PWD/unit_tests/task_p30w_s2r_rate/spin"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
if [[ -f "$t/SHA256SUMS" ]];then sha256sum --quiet -c "$t/SHA256SUMS";fi
case ${1:-verify} in
   verify)
    "$py" -Bm unittest discover -s "$t" -v
    "$py" -Bm s2r_rate.spin_run verify ;;
   *) [[ ! -e "$1" && ! -L "$1" ]] || exit 2
    "$py" -Bm s2r_rate.spin_run "$1" ;;
esac
