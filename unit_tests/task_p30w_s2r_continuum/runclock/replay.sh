#!/usr/bin/env bash
set -euo pipefail
taskset -pc 0-3 $$ >/dev/null
cd "$(dirname "$0")/../../.."
t=$PWD/unit_tests/task_p30w_s2r_continuum/runclock
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" LANGCHAIN_TRACING_V2=false LANGSMITH_TRACING=false LANGCHAIN_TRACING=false HF_HUB_OFFLINE=1
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=1 MUJOCO_GL=egl
case "${1:-verify}" in
run)
  [[ $# -eq 2 || $# -eq 3 ]] || exit 2
  "$py" -Bum s2r_continuum.runclock_batch "${@:2}";;
score) "$py" -Bum s2r_continuum.runclock_report "$2" "$3";;
verify)
  sha256sum --quiet -c "$t/SHA256SUMS"
  sha256sum --quiet -c "$t/原始.sha256"
  "$py" -B -m unittest discover -v -s "$t"
  "$py" -Bum s2r_continuum.runclock_report "$t/实跑";;
*) exit 2;;
esac
