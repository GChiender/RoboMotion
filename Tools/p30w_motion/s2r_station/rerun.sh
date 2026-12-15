#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
gpu="$HOME/miniconda3/envs/isaaclab/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_station"
q="$u/main"
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
export MUJOCO_GL=egl
mode=${1:-summary}
job(){ "$py" -Bu -m "s2r_station.$1" "${@:2}"; }
case "$mode" in
 summary) cat "$q/逐站复核.md";;
 prior) shift;exec bash Tools/p30w_motion/s2r_foresight/rerun.sh "$@";;
 coverage) job rooms "${2:-6}";;
 registry) job registry;;
 tours)
   work=$(mktemp -d)
   trap 'rm -r -- "$work"' EXIT
   job tour batch "$work/全图签收" "${2:-8}"
   diff -qr "$work/全图签收" "$q/全图签收"
   job tour_verify;;
 fleet|inspect|queue|demo) job agent "$@";;
 demo-route) job tour "$@";;
 drive|timing|loc|lateral) shift;exec bash "$u/$mode/replay.sh" "$@";;
 restore) job recover restore "$o";;
 verify) "$py" -B "$q/verify.py" --local;;
 check|simulate)
   work=$(mktemp -d)
   trap 'rm -r -- "$work"' EXIT
   n=${2:-8}
   [[ $n =~ ^([1-9]|1[0-6])$ ]] || exit 2
   src=$q
   if [[ $mode == simulate ]]; then src=$work;fi
   compare(){
     for x in 单穿/回执.json 单穿/设计.json;do cmp "$src/$1/$x" "$q/$1/$x";done
     for x in 单穿.json 单穿.csv 单穿签收.csv;do cmp "$work/$1/核验/$x" "$q/$1/核验/$x";done
   }
   for label in 原路 延长;do
     mkdir "$work/$label"
     if [[ $mode == simulate ]];then job run run "$work/$label/单穿" "$n";fi
     job run check "$src/$label/单穿" "$n" "$work/$label/核验"
     compare "$label"
   done
   if [[ $mode == simulate ]];then bash "$q/batch.sh" "$work" "$work/接点" run "$n";fi
   "$py" -Bu - "$src" "$work" "$n" <<'PY'
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from s2r_station.contact import MODES,EVENTS
import sys,subprocess
def check(case):
    path=Path('接点')/case[0]/case[1]
    out=Path(sys.argv[2])/path
    out.mkdir(exist_ok=True,parents=True)
    code='from s2r_station.contact import score,Path,sys;score(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],sys.argv[4])'
    subprocess.run([sys.executable,'-Bu','-c',code,Path(sys.argv[1])/path,out/'核验',case[1],case[0]],check=True)
with ThreadPoolExecutor(max_workers=max(1,int(sys.argv[3])//2)) as pool:
    list(pool.map(check,[(e,m) for e in EVENTS for m in MODES]))
PY
   for g in "$work"/接点/*/*;do compare "${g#"$work"/}";done
   echo "MATCH $mode";;
 *) echo 'summary | fleet | registry | coverage | inspect | queue | demo | demo-route | tours | verify | check | simulate | restore | drive | timing | loc | lateral | prior' >&2;exit 2;;
esac
