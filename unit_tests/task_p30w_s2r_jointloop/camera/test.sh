#!/bin/bash
set -eu
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py=$HOME/miniconda3/envs/isaaclab/bin/python
d=unit_tests/task_p30w_s2r_jointloop/camera
date -u
"$py" -V
echo "$py -B -m unittest discover -v -s $d"
"$py" -B -m unittest discover -v -s "$d"
