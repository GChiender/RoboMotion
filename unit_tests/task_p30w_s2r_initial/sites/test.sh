#!/bin/bash
set -eu
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export LANGCHAIN_TRACING_V2=false LANGSMITH_TRACING=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
d=unit_tests/task_p30w_s2r_initial/sites
date -u
"$py" -B - <<'PY'
import importlib.metadata as p
import sys
from s2r_initial import sites
import policy_input
print(sys.executable,sys.version)
for x in ['numpy','mujoco','langgraph','Pillow']:print(x,p.version(x))
print('ONNX runtime',policy_input.ort.__version__)
for name,h in policy_input.HASHES.items():
    policy_input._checked(policy_input.DEFAULT,name)
    print(name,h)
PY
taskset -c 4-9 "$py" -B -m unittest discover -s "$d" -v
