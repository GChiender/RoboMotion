#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false MUJOCO_GL=egl
[[ "$1" = /* && ! -e $1 && ! -L $1 ]] || exit 2
date -u
unset CUDA_VISIBLE_DEVICES LIBGL_ALWAYS_SOFTWARE __EGL_VENDOR_LIBRARY_FILENAMES
"$HOME/miniconda3/envs/p30-sim2sim/bin/python" -Bum s2r_endtour.source "$1"
taskset -c 8,10,12,14 "$HOME/miniconda3/envs/isaaclab/bin/python" -Bum s2r_continuum.long_measure "$1"
date -u
