#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
gpu="$HOME/miniconda3/envs/isaaclab/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_unseen"
q="$u/main"
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
export MUJOCO_GL=egl
mode=${1:-summary}
job(){ "$py" -Bu -m "s2r_unseen.$1" "${@:2}"; }
case "$mode" in
 summary) cat "$q/陌生地图.md";;
 prior) shift;exec bash Tools/p30w_motion/s2r_still/rerun.sh "$@";;
 coverage) job rooms "${2:-8}";;
 fleet|run|inspect|queue) job agent "$@";;
 phase|clock|cadence|optic) shift;exec bash "$u/$mode/replay.sh" "$@";;
 restore) job recover restore "$o";;
 verify) "$py" -B "$q/verify.py" --local;;
 check|simulate)
   work=$(mktemp -d)
   trap 'rm -r -- "$work"' EXIT
   n=${2:-8}
   for g in 空场 单穿 后向;do
     normal="$q/试验/$g"
     detour="$q/东廊/$g"
     if [[ $mode == simulate ]]; then
       normal="$work/试验/$g"
       detour="$work/东廊/$g"
       mkdir -p "$work/试验" "$work/东廊"
       if [[ $g == 后向 ]];then job run schedule "$work/试验/空场";fi
       job run "$normal" "$n"
       job detour run "$detour"
       cmp "$normal/回执.json" "$q/试验/$g/回执.json"
       cmp "$detour/回执.json" "$q/东廊/$g/回执.json"
     fi
     job rating "$normal" "$work/核验" "$n"
     "$py" -B -c 'from s2r_unseen.detour import check,Path,sys; check(*map(Path,sys.argv[1:]))' "$detour" "$work/对照"
     for f in "$g.json" "$g.csv" "${g}签收.csv";do
       cmp "$work/核验/$f" "$q/试验/核验/$f"
       cmp "$work/对照/$f" "$q/东廊/核验/$f"
     done
   done
   job diagnostic "$work/几何复核.csv"
   cmp "$work/几何复核.csv" "$q/试验/核验/几何复核.csv"
   echo "MATCH $mode";;
 *) echo 'summary / fleet / inspect 空场/Z426 / run 单穿/Z431 / queue 单穿/Z431 后向/Z432 / check / simulate / restore' >&2;exit 2;;
esac
