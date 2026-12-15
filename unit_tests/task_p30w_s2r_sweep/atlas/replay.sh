#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
a=unit_tests/task_p30w_s2r_sweep/atlas
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
sha256sum --quiet -c "$a/SHA256SUMS"
sha256sum --quiet -c "$a/输入.sha256"
"$py" -B -m unittest discover -v -s "$a"
"$py" -B -m unittest discover -v -s unit_tests/task_p30w_s2r_refuge/main -p 'test_atlas.py'
tmp="$(mktemp -d "$PWD/$a/.repeat.XXXXXXXX")"
printf '新复算目录 %s\n' "$tmp"
"$py" -B -m s2r_sweep.atlas "$tmp"
for f in 巡检布局.html 目录.csv 输入.sha256;do cmp "$a/$f" "$tmp/$f";done
for w in 1320 390;do
    /usr/bin/python3 "$a/check_webkit.py" "$tmp/巡检布局.html" "$w" "$tmp/map$w.png"
done
echo "三文件逐字节一致，两个视口通过交互检查"
