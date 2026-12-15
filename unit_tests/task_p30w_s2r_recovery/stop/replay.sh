#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
t=$PWD/unit_tests/task_p30w_s2r_recovery/stop
ka=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/停车航向01
set -- "${1:-check}"
case "$1" in
 build) out="$t/正式" ;;
 simulate|check) out=$(mktemp -d "$t/check.XXXXXXXX"); echo "$out" ;;
 *) exit 2 ;;
esac
if [[ $1 != check ]];then
 "$py" -B -m s2r_recovery.stop_fork "$ka" "$out/长停" long & a=$!
 "$py" -B -m s2r_recovery.stop_fork "$ka" "$out/扰动" all & b=$!
 wait "$a";wait "$b"
 "$py" -B -m s2r_recovery.stop_extension "$ka" "$out"
 if [[ $1 == simulate ]]; then
   for s in 长停 扰动 延长;do diff -qr "$out/$s" "$t/正式/$s";done
 fi
fi

src=$out
if [[ $1 == check ]];then src="$t/正式";fi
"$py" -B -m s2r_recovery.stop_score "$ka" "$src" "$out/复核"
if [[ $1 != build ]];then diff -qr "$out/复核" "$t/正式/复核";fi
echo "MATCH $1"
