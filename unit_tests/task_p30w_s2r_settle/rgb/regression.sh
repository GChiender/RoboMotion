#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
d=unit_tests/task_p30w_s2r_settle/rgb
date -u
"$py" -B -m unittest discover -v -s "$d"
"$py" -B -m unittest discover -v -s unit_tests/task_p30w_s2r_jointloop/integrated -p 'test_sight.py'
"$py" -B -m unittest discover -v -s unit_tests/task_p30w_s2r_jointloop/integrated -p 'test_bus.py'
"$py" -B -m unittest discover -v -s unit_tests/task_p30w_s2r_traction/rgb -p 'test_gate.py'
date -u
