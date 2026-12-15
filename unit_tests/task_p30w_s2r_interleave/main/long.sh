#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false
[[ "$1" = /* && ! -e $1 && ! -L $1 ]] || exit 2
"$HOME/miniconda3/envs/p30-sim2sim/bin/python" -Bm s2r_interleave.stress prepare "$1"
date -u
taskset -c 8-11 "$HOME/miniconda3/envs/isaaclab/bin/python" -Bu -m s2r_interleave.stress run "$1"
date -u
