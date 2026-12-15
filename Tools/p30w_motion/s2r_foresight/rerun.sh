#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
gpu="$HOME/miniconda3/envs/isaaclab/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_foresight"
q="$u/main"
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
export MUJOCO_GL=egl
mode=${1:-summary}
job(){ "$py" -Bu -m "s2r_foresight.$1" "${@:2}"; }
case "$mode" in
 summary) cat "$q/巡检预判.md";;
 prior) shift;exec bash Tools/p30w_motion/s2r_unseen/rerun.sh "$@";;
 coverage) job rooms "${2:-8}";job challenge;;
 fleet) job fleet;;
 inspect|queue|demo|demo-trip) job agent "$@";;
 phase|contact|panel|localize|arrival) shift;exec bash "$u/$mode/replay.sh" "$@";;
 restore) job recover restore "$o";;
 verify) "$py" -B "$q/verify.py" --local;;
 check|simulate)
   work=$(mktemp -d)
   trap 'rm -r -- "$work"' EXIT
   n=${2:-8}
   for g in 空场 单穿 后向;do
     for group in 原路 预判 补测;do
       if [[ "$group" == 补测 && "$g" != 单穿 ]];then continue;fi
       mkdir -p "$work/$group"
       src="$q/$group"
       if [[ "$mode" == simulate ]];then src="$work/$group";fi
       if [[ "$group" == 补测 ]];then
         if [[ $mode == simulate ]];then job approach "$src" "$work/$group/核验" run
         else job approach "$src" "$work/$group/核验" check;fi
       else
         if [[ $mode == simulate ]];then
           if [[ "$g" == 后向 && "$group" == 原路 ]];then job run schedule "$work/原路/空场"; fi
           job run run "$src/$g" "$n"
         fi
         job run check "$src/$g" "$n" "$work/$group/核验"
       fi
       cmp "$src/$g/回执.json" "$q/$group/$g/回执.json"
       cmp "$src/$g/设计.json" "$q/$group/$g/设计.json"
       for f in "$g.json" "$g.csv" "${g}签收.csv";do
         cmp "$work/$group/核验/$f" "$q/$group/核验/$f"
       done
     done
   done
   echo "MATCH $mode";;
 *) echo "请选择 summary / fleet / coverage / inspect / queue / demo / demo-trip / verify / check / simulate / restore / phase / contact / panel / localize / arrival / prior" >&2;exit 2;;
esac
