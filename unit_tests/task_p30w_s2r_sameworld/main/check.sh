#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
source unit_tests/task_p30w_s2r_continuum/main/cpu.sh
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
a=$PWD/unit_tests/task_p30w_s2r_sameworld/main
if [[ ${1:-} == official ]];then
 for i in $(seq 1 500);do
    [[ $(find "$a/连续/日志" -name '*.rc' |wc -l) -eq 36 ]] && break
    sleep 3
 done
 [[ $(grep -l '^0$' "$a"/连续/日志/*.rc|wc -l) -eq 36 ]] || exit 3
 "$py" -Bum s2r_sameworld.audit after "$a/连续" "$a/评估" 4
else
 p=$(mktemp -d)
 echo "复核目录 $p"
 "$py" -Bum s2r_sameworld.audit before "$a/物理" "$p/旧版" 4
 "$py" -Bum s2r_sameworld.audit after "$a/连续" "$p/评估" 4
 for k in 旧版 评估;do diff -qr "$a/$k" "$p/$k";done
 echo 'MATCH all audit tables'
fi
