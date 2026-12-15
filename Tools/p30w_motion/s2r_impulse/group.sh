#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false MUJOCO_GL=egl
root=${1:?new directory}
jobs=${2:-8}
[[ $jobs =~ ^([1-9]|1[0-2])$ ]]
shift 2
mkdir -p "$root/log"
printf "%s\n" "$@" | xargs -r -n1 -P"$jobs" bash -eu -c '
    site=$2
    [[ $site =~ ^K6(0[1-9]|[12][0-9]|3[0-2])$ && ! -e "$1/ok/$site" ]]
    "$HOME/miniconda3/envs/p30-sim2sim/bin/python" -Bu -m s2r_impulse.routes "$1" "$site" >"$1/log/$site.txt" 2>&1
    tail -1 "$1/log/$site.txt"
' _ "$root"
