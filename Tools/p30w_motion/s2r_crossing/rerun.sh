#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
gpu="$HOME/miniconda3/envs/isaaclab/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_crossing"
q="$u/main"
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
mode=${1:-summary}
job(){ "$py" -Bu -m "s2r_crossing.$1" "${@:2}"; }
case "$mode" in
    summary) cat "$q/路口预警.md";;
    run|inspect) job agent "$@";;
    tread|hazard|vision|settle|view) shift;exec bash "$u/$mode/replay.sh" "$@";;
    restore) job recover restore "$o";;
    verify) "$py" -B "$q/verify.py" --local;;
    check|simulate)
        scratch=$(mktemp -d)
        trap 'rm -r -- "$scratch"' EXIT
        input="$q"
        if [[ $mode == simulate ]];then
            job experiment "$scratch/三维" "${2:-12}" full
            cmp "$q/三维/回执.json" "$scratch/三维/回执.json"
            input=$scratch
        fi
        job grade "$input/三维" "$scratch/核验" "${2:-6}"
        diff -qr "$q/核验" "$scratch/核验"
        job ledger "$scratch/回执" "$input"
        diff -qr "$q/回执" "$scratch/回执"
        echo "MATCH $mode";;
    scan|list|routes|dispatch|one|patrol|atlas|link|reconcile|review|outage|pending|renew|cycle|drive|chart|periodic|slip|optics|entry|resume)
        exec bash Tools/p30w_motion/s2r_stride/rerun.sh "$@";;
    *) echo 'summary / inspect U801 / run U801 right / check / simulate / view verify / restore' >&2; exit 2;;
esac
