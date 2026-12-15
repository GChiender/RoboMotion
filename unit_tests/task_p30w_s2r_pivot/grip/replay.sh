#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
u=unit_tests/task_p30w_s2r_pivot/grip
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
case "${1:-verify}" in
    verify)
        sha256sum --quiet -c "$u/SHA256SUMS"
        "$py" -B -m unittest discover -v -s "$u"
        tmp=$(mktemp -d "$u/recheck-XXXXXXXX")
        trap 'rm -r -- "$tmp"' EXIT
        target="$tmp/正式";;
    run) target="${2:?new output path required}";;
    *) exit 2;;
esac
"$py" -Bu -m s2r_pivot.grip "$target"
for file in 序列.csv 接触.csv 轮组.csv 窗口.csv 核验.json
do
    cmp "$target/$file" "$u/正式/$file"
done
echo "MATCH grip"
