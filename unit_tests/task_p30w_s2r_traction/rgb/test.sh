#!/bin/bash
set -eu
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
sp=$HOME/miniconda3/envs/p30-sim2sim/bin/python
dir=unit_tests/task_p30w_s2r_traction/rgb
date -u
"$sp" -V
if [ "${1:-}" = regression ]; then
 for d in unit_tests/task_p30w_s2r_rgb/main unit_tests/task_p30w_s2r_recheck/rgb/live; do
    echo "$sp -B -m unittest discover -v -s $d"
    "$sp" -B -m unittest discover -v -s "$d"
 done
else
 echo "$sp -B -m unittest discover -v -s $dir"
 "$sp" -B -m unittest discover -v -s "$dir"
fi
