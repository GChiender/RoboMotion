#!/usr/bin/env bash
set -euo pipefail
q=$(dirname "$(realpath "$0")")
cd "$q/../../.."
p=Tools/p30w_motion/s2r_unified/replay.sh
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false MUJOCO_GL=egl
case $1 in
  map)
    "$py" -B -m s2r_unified.atlas build
    "$py" -B -m s2r_unified.atlas verify
    node "$q/atlas.mjs" "$q/巡检地图.html" "$q/预览";;
  queue)
    "$py" -Bu "$q/queue_check.py"
    for k in native clean pauseC pauseR seven missing releaseR;do
      rc=0
      "$p" schedule "$k" >"$q/test-$k.json" || rc=$?
      [[ $rc -eq 3 || ( $k == pauseC && $rc -eq 0 ) ]]
      cmp "$q/test-$k.json" "$q/调度/$k.json"
    done
    rc=0
    "$p" dispatch "$q/重跑" pauseR V702 V703 > "$q/独立重跑.json" || rc=$?
    [[ $rc == 3 ]]
    diff -qr "$q/重跑/试验/pauseR/4/ok/V702" "$q/恢复/试验/pauseR/4/ok/V702"
    echo 'MATCH queue';;
  *) exit 2;;
esac
