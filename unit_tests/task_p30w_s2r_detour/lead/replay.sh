#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
t="$PWD/unit_tests/task_p30w_s2r_detour/lead"
a="$PWD/unit_tests/task_p30w_s2r_watch/main"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
out=$(mktemp -d "$t/replay.XXXXXXXX")/output
echo "$out"
"$py" -B -m unittest discover -v -s "$t"
"$py" -Bu -m s2r_detour.lead_review "$a" "$out"
diff --recursive --brief "$t/正式" "$out"
echo 'MATCH 48 traversals, 96 episodes and 6768 frame pairs'
