#!/bin/bash
set -eu
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
py=$HOME/miniconda3/envs/isaaclab/bin/python
d=unit_tests/task_p30w_s2r_clock/image
date -u
"$py" -B -c 'import sys,cv2,numpy,scipy; print(sys.executable,sys.version,cv2.__version__,numpy.__version__,scipy.__version__)'
taskset -c 0-3 "$py" -B -m unittest discover -v -s "$d"
