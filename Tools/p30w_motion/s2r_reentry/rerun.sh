#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
gpu="$HOME/miniconda3/envs/isaaclab/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_reentry"
q="$u/main"
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
export MUJOCO_GL=egl
mode=${1:-summary}
job(){ "$py" -Bu -m "s2r_reentry.$1" "${@:2}"; }
case "$mode" in
    summary) cat "$q/转向再入.md";;
    run|inspect) job agent "$@";;
    standard|fleet) job fleet "$@";;
    brake|support|vision|view) shift;exec bash "$u/$mode/replay.sh" "$@";;
    maps)
        scratch=$(mktemp -d)
        trap 'rm -r -- "$scratch"' EXIT
        job atlas rebuild "$o" "$scratch/总览.html"
        cmp "$scratch/总览.html" "$u/view/正式/巡检地图.html"
        node "$q/atlas_check.cjs" "$scratch/总览.html"
        echo "MATCH maps";;
    restore) job recover restore "$o";;
    verify) "$py" -B "$q/verify.py" --local;;
    check|simulate)
        scratch=$(mktemp -d)
        trap 'rm -r -- "$scratch"' EXIT
        input="$q"
        if [[ $mode == simulate ]];then
            job run "$scratch/先导" "${2:-8}" pilot
            job formal "$scratch/三维" "${2:-8}" matched
            job formal "$scratch/突现" "${2:-8}" truncated
            job novel "$scratch/留出" "${2:-8}"
            job short "$scratch/短段" "${2:-8}"
            input=$scratch
        fi
        for group in 三维 留出 先导 突现 短段;do
            cmp "$input/$group/回执.json" "$q/$group/回执.json"
            job grade "$input/$group" "$scratch/核验" "${2:-5}"
        done
        diff -qr "$q/核验" "$scratch/核验"
        echo "MATCH $mode";;
    prior) shift; exec bash Tools/p30w_motion/s2r_clearview/rerun.sh "$@";;
    scan|list|routes|dispatch|one|patrol|atlas|link|reconcile|review|outage|pending|renew|cycle|drive|chart|periodic|slip|optics|entry|resume)
        exec bash Tools/p30w_motion/s2r_clearview/rerun.sh "$@";;
    *) echo 'summary / inspect U801 / run U801 left forecast900 / check / simulate / view verify / restore' >&2; exit 2;;
esac
