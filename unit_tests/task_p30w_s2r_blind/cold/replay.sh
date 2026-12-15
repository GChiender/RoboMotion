#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
d="$PWD/unit_tests/task_p30w_s2r_blind/cold"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
case "${1:-check}" in
 check) "$py" -B -m s2r_blind.cold_check evidence "$d/正式" "$d/正式"; sha256sum --quiet -c "$d/SHA256SUMS";;
 restore) "$py" -Bu "$d/replay.py";;
 *) echo 'replay.sh [check|restore]' >&2; exit 2;;
esac
