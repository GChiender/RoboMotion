#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
here=$PWD/unit_tests/task_p30w_s2r_arrival/contact
root="$HOME/Workspace/RoboDog/实验"
o="$root/P30W_仿真训练/手动双向三圈_20261212T100859Z"
raw="$root/P30W_动作整理/手动双向三圈_20261212T100859Z/主操作段_原频率.npz"
case "${1:-verify}" in
 build) out="$here/正式" ;;
 verify) out="$(mktemp -d "$here/replay.XXXXXXXX")/out" ;;
 *) exit 2 ;;
esac
echo "$out"
for stage in run clock;do "$HOME/miniconda3/envs/p30-sim2sim/bin/python" -B -m "s2r_arrival.contact_$stage" "$o" "$raw" "$out"; done
for stage in bounds check robust;do "$HOME/miniconda3/envs/isaaclab/bin/python" -B -m "s2r_arrival.contact_$stage" "$out"; done
if [[ ${1:-verify} == verify ]];then
 diff -qr --exclude=制动约束.md "$out" "$here/正式"
 echo MATCH
fi
