#!/usr/bin/env bash
# Offline only. Each rerun creates a fresh output tree.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
u=$PWD/unit_tests/task_p30w_s2r_recovery/main
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
case "${1:-check}" in
 check) exec bash "$u/verify.sh" ;;
 restore) exec "$py" -Bu -m s2r_recovery.restore "$o/备份" ;;
 site) shift; exec "$py" -Bu -m s2r_recovery.mission "$@" ;;
 simulate) ;;
 *) echo 'Usage: rerun.sh [check|site K201|simulate|restore]' >&2; exit 2 ;;
esac
tmp=$(mktemp -d)
echo "$tmp"
"$py" -Bu -m s2r_recovery.simulate "$tmp/开发" pilot 12
"$py" -Bu -m s2r_recovery.simulate "$tmp/复验" rest 16
"$py" -Bu -m s2r_recovery.edge "$tmp/相位" 12
"$py" -Bu -m s2r_recovery.recheck "$tmp/净空" 12
for part in 开发 复验 相位 净空;do
 "$py" -Bu -m s2r_recovery.validate "$tmp/$part" "$tmp/${part}核对" 10
 diff -qr "$tmp/${part}核对" "$u/${part}核对"
done
