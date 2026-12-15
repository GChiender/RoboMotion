#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
u=$PWD/unit_tests/task_p30w_s2r_recovery/main
tmp=$(mktemp -d)
echo "$tmp"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
for part in 开发 复验 相位 净空;do
 "$py" -Bu -m s2r_recovery.validate "$u/$part" "$tmp/$part" 12
 if [[ -d $u/${part}核对 ]];then diff -qr "$tmp/$part" "$u/${part}核对";fi
done
