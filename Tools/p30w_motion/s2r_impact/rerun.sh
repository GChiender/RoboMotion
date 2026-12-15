#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
u="$PWD/unit_tests/task_p30w_s2r_impact"
b="$u/main"
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
job() { "$py" -Bu -m "s2r_impact.$1" "${@:2}"; }
mode=${1:-check}
case "$mode" in
  list|patrol) exec Tools/p30w_motion/s2r_reserve/rerun.sh "$@" ;;
  site) shift; job replay "$@"; exit $? ;;
  restore) job archive_check "$o/备份" "$b"; exit 0 ;;
  simulate|check) ;;
  *) echo 'rerun.sh list | patrol N411 | site N415 near sector sr9 | check | simulate | restore' >&2;exit 2 ;;
esac
tmp=$(mktemp -d)
echo "$tmp"
root="$b"
if [[ "$mode" == simulate ]];then
 root="$tmp"
 job run "$tmp/全程" 18
 job transfer "$tmp/轮地" 16
 job near "$tmp/近距" 16
 for group in 全程 轮地/m57 轮地/a54 近距;do
   for n in 设计 回执;do cmp "$tmp/$group/$n.json" "$b/$group/$n.json";done
 done
fi
job evaluate "$root" "$tmp/核验" 18
job verify "$tmp/核验"
diff -qr "$tmp/核验" "$b/核验"
job warning "$root" "$tmp/预警" 18
diff -qr "$tmp/预警" "$b/预警"
echo "MATCH $mode"
