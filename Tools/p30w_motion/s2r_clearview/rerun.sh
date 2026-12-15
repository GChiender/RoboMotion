#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
gpu="$HOME/miniconda3/envs/isaaclab/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_clearview"
q="$u/main"
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
export MUJOCO_GL=egl
mode=${1:-summary}
job(){ "$py" -Bu -m "s2r_clearview.$1" "${@:2}"; }
case "$mode" in
    summary) cat "$q/接近视野.md";;
    failures) job refusal;;
    run|inspect) job agent "$@";;
    low|depth|camera|load|rate|history) shift; [[ $mode != history ]] || mode=atlas;exec bash "$u/$mode/replay.sh" "$@";;
    restore) job recover restore "$o";;
    verify) "$py" -B "$q/verify.py" --local;;
    view)
        scratch=$(mktemp -d)
        trap 'rm -r -- "$scratch"' EXIT
        job view "$q/三维" "$scratch/巡检对照.html"
        cmp "$scratch/巡检对照.html" "$u/view/正式/巡检对照.html"
        echo "MATCH view";;
    check|simulate)
        scratch=$(mktemp -d)
        trap 'rm -r -- "$scratch"' EXIT
        input="$q"
        if [[ $mode == simulate ]];then
            job experiment "$scratch/先导" "${2:-8}" pilot
            job matrix "$scratch/三维" "${2:-8}"
            mkdir "$scratch/相位"
            job phase "$scratch/相位/三维" "${2:-8}"
            job live "$scratch/在线" "${2:-4}"
            job slope run "$scratch/坡面" "${2:-4}"
            job shorttarget run "$scratch/矮障" "${2:-4}"
            job tracking run "$scratch/跟踪" "${2:-4}"
            for group in 三维 先导 相位/三维 在线 坡面 矮障 跟踪;do
                cmp "$scratch/$group/回执.json" "$q/$group/回执.json"
            done
            input=$scratch
        fi
        job grade "$input" "$scratch/核验" "${2:-5}"
        job livegrade "$input/在线" "$scratch/平面投影" "${2:-3}"
        job slope check "$input/坡面" "$scratch/深度联动" "${2:-3}"
        job shorttarget check "$input/矮障" "$scratch/低障联动" "${2:-3}"
        job tracking check "$input/跟踪" "$scratch/跟踪联动" "${2:-3}"
        for group in 核验 平面投影 深度联动 低障联动 跟踪联动;do diff -qr "$q/$group" "$scratch/$group";done
        echo "MATCH $mode";;
    scan|list|routes|dispatch|one|patrol|atlas|link|reconcile|review|outage|pending|renew|cycle|drive|chart|periodic|slip|optics|entry|resume)
        exec bash Tools/p30w_motion/s2r_crossing/rerun.sh "$@";;
    *) echo 'summary / inspect U801 / run U801 right / check / simulate / view verify / restore' >&2; exit 2;;
esac
