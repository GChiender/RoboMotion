#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
u="$PWD/unit_tests/task_p30w_s2r_pivot/rate"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
sha256sum --quiet -c "$u/SHA256SUMS"
case "${1:-verify}" in
    verify)
        "$py" -B -m unittest discover -v -s "$u"
        tmp=$(mktemp -d)
        trap 'rm -r -- "$tmp"' EXIT
        "$py" -Bu -m s2r_pivot.rate_score "$u/正式" "$tmp"
        "$py" -Bu -m s2r_pivot.rate_review "$u/正式" "$tmp"
        for name in 轨迹.csv 分窗.csv 汇总.csv 逐轴.csv 审计.json;do cmp "$u/正式/$name" "$tmp/$name";done
        echo "MATCH rate metrics" ;;
    run)
        out="${2:?new output directory required}"
        if [[ -e "$out" || -L "$out" ]];then echo '目标目录已存在';exit 2;fi
        "$py" -Bu -m s2r_pivot.rate_roll "$out"
        "$py" -Bu -m s2r_pivot.rate_score "$out" "$out"
        "$py" -Bu -m s2r_pivot.rate_review "$out" "$out"
        diff -qr -x '报告.md' "$u/正式" "$out"
        echo "MATCH rate trajectories" ;;
    *) exit 2 ;;
esac
