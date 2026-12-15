#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
gpu="$HOME/miniconda3/envs/isaaclab/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_earlystop"
q="$u/main"
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
export MUJOCO_GL=egl
mode=${1:-summary}
job(){ "$py" -Bu -m "s2r_earlystop.$1" "${@:2}"; }
case "$mode" in
    summary) cat "$q/预警撤权.md";;
    standard|fleet) job fleet "$@";;
    run|inspect) job agent "$@";;
    turn|panel|coast|split|view) shift;exec bash "$u/$mode/replay.sh" "$@";;
    routes)
        scratch=$(mktemp -d)
        trap 'rm -r -- "$scratch"' EXIT
        job routes_page "$o/视觉/预警撤权01" "$scratch/新图巡检.html"
        cmp "$scratch/新图巡检.html" "$u/view/正式/新图巡检.html"
        node "$q/route_check.cjs" "$scratch/新图巡检.html";;
    pages) job pages "$o";;
    restore) job recover restore "$o";;
    verify) "$py" -B "$q/verify.py" --local;;
    check|simulate)
        scratch=$(mktemp -d)
        trap 'rm -r -- "$scratch"' EXIT
        input="$q"
        if [[ $mode == simulate ]];then
            for g in 原段 短段 突现; do job trial "$scratch/$g" "${2:-8}"; done
            job fixtures "$scratch/面板" "${2:-8}"
            job newworld "$scratch/新图" "${2:-8}"
            job credit "$scratch/净空" "${2:-8}"
            input=$scratch
        fi
        for group in 原段 短段 突现 面板 新图 净空;do
            cmp "$input/$group/回执.json" "$q/$group/回执.json"
            job grade "$input/$group" "$scratch/核验" "${2:-5}"
        done
        job compare "$input" "$scratch/核验"
        diff -qr "$q/核验" "$scratch/核验"
        echo "MATCH $mode";;
    prior) shift; exec bash Tools/p30w_motion/s2r_reentry/rerun.sh "$@";;
    maps|scan|list|routes|dispatch|one|patrol|atlas|link|reconcile|review|outage|pending|renew|cycle|drive|chart|periodic|slip|optics|entry|resume)
        exec bash Tools/p30w_motion/s2r_reentry/rerun.sh "$@";;
    *) echo 'summary / inspect 新图 V909 / run 原段 V905 early_forecast / check / simulate / view verify / restore' >&2; exit 2;;
esac
