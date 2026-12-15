#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false MUJOCO_GL=egl
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_pairpath"
q="$u/main"
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
job(){ "$py" -Bu -m "s2r_pairpath.$1" "${@:2}"; }
mode=${1:-summary}
case "$mode" in
 summary) cat "$q/双摄链路.md";;
 schedule) job schedule "${2:-native}";;
 replay-queue|dispatch) job dispatch "$@";;
 prior) shift;exec bash Tools/p30w_motion/s2r_camloop/replay.sh "$@";;
 link|cadence|outage|content) shift;exec bash "$u/$mode/replay.sh" "$@";;
 verify) "$py" -B "$q/verify.py" --local;;
 restore) job recover restore "$o";;
 atlas) job atlas verify;;
 check)
    "$py" -Bu - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
from s2r_pairpath.response import collect,HERE,sha,save
from s2r_pairpath.measure import process
from s2r_pairpath.bounds import sweep
def digest(d):return {p.name:sha(p) for p in d.iterdir()}
with TemporaryDirectory(prefix='clock-check-') as temp:
    dst=Path(temp)/'巡检'
    d=Path(temp)/'分析'
    process(d);save(d,'跨钟',sweep())
    if digest(d)!=digest(HERE/'分析'):raise ValueError('changed timing')
    collect(dst,HERE)
    if digest(dst)!=digest(HERE/'巡检'):raise ValueError('changed result')
    print('MATCH 70')
PY
    ;;
 simulate)
    [[ -n ${2:-} && ! -e $2 && ! -L $2 ]] || exit 2
    mkdir "$2"; dest=$(realpath "$2")
    bash "$q/batch.sh" "$dest" "${3:-8}" V{701..732}
    job response "$dest/巡检" "$dest"
    diff -qr "$q/巡检" "$dest/巡检";;
 *) echo 'summary | schedule [native|rx20|rx20p14] | replay-queue PROFILE V702 V703 | dispatch NEW_DIRECTORY PROFILE V702 | verify | check | atlas | simulate NEW_DIRECTORY | restore | prior | link | cadence | outage | content' >&2;exit 2;;
esac
