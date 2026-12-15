#!/bin/bash
# Start in the RoboDog worktree. The second run is written separately from the sealed evidence.
set -euo pipefail
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
dir="$PWD/unit_tests/task_p30w_s2r_async"
tmp=$(mktemp -d)
echo "$tmp"
while read -r suite;do
    py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
    case "$suite" in
        */clock|*/image|*/optic|*/camera|task_p30w_s2r_contact/rgb|task_p30w_s2r_contact/verify_wheel) py=$HOME/miniconda3/envs/isaaclab/bin/python ;;
    esac
    "$py" -B -m unittest discover -v -s "$PWD/unit_tests/$suite" > "$tmp/${suite//\//_}.txt" 2>&1
    tail -3 "$tmp/${suite//\//_}.txt"
done < <(grep '^task_' "$dir/main/regression.txt")
