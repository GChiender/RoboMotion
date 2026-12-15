#!/usr/bin/env bash
# Local only. Keep prior evidence untouched.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
src=Tools/p30w_motion/s2r_contactfit
test_dir=unit_tests/task_p30w_s2r_contactfit/vault
archive=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/备份
raw=$HOME/Workspace/RoboDog/实验/P30W_运动采集/手动双向三圈_20261212T100859Z
tmp=$(mktemp -d)
echo "本次输出 $tmp"
case "${1:-all}" in
    all|mission|motion|data) ;;
    *) exit 2;;
esac
if [[ ${1:-all} == all || ${1:-all} == motion ]]; then
    "$py" -I -B "$src/vault_motion.py" "$archive" "$test_dir/frozen" "$tmp/motion.json"
    cmp "$tmp/motion.json" "$test_dir/motion.json"
fi
if [[ ${1:-all} == all || ${1:-all} == data ]]; then
    "$py" -I -B "$src/vault_time.py" "$archive" "$raw" "$tmp/clock.json"
    "$py" -I -B "$src/vault_packets.py" "$archive" "$raw" "$tmp/frames.json"
    "$py" -I -B "$src/vault_index.py" "$archive" "$raw" "$tmp/causal.csv"
    for file in clock.json frames.json causal.csv;do cmp "$tmp/$file" "$test_dir/$file";done
fi
if [[ ${1:-all} == all || ${1:-all} == mission ]]; then
    "$py" -I -B "$src/vault.py" "$archive" "$test_dir/frozen" "$tmp/reproduction.json"
    cmp "$tmp/reproduction.json" "$test_dir/reproduction.json"
fi
