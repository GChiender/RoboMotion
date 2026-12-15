#!/usr/bin/env bash
# Read archived records. All simulation outputs are written under a fresh directory.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
base="$HOME/Workspace/RoboDog/实验"
o="$base/P30W_仿真训练/手动双向三圈_20261212T100859Z"
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
t=unit_tests/task_p30w_s2r_margin/main
d="$o/视觉/停靠裕量01"
mode=${1:-check}
case "$mode" in
 restore) exec "$py" -B "$t/restore_local.py" "$o/备份" ;;
 check|simulate) ;;
 *) echo "usage: $0 [check|restore|simulate]" >&2; exit 2 ;;
esac
run_margin() {
 local module="$1"
 shift
 "$py" -B -m "s2r_margin.$module" "$@"
}
n=${WORKERS:-12}
[[ "$n" =~ ^([1-9]|1[0-9]|2[0-4])$ ]] || exit 2
work=$(mktemp -d)
echo "Working in $work"
src="$d"
groups=(全图 压力 按需 共模 时序延长)
if [[ $mode == simulate ]];then
 src="$work"
 run_margin experiment "$o" "$src/全图" development "$n"
 run_margin experiment "$o" "$src/压力" stress "$n"
 run_margin late "$o" "$src/按需" "$n"
 run_margin common "$o" "$src/共模" "$n"
 run_margin extension "$o" "$src/时序延长"
 run_margin linger "$o" "$src/延停" 5
 for group in "${groups[@]}" 延停;do
  diff -qr "$d/$group" "$src/$group"
 done
fi
for group in "${groups[@]}";do
 run_margin verify "$o" "$src" "$group" "$work/${group}核验" "$n"
 diff -qr "$d/${group}核验" "$work/${group}核验"
done
run_margin compare "$o" "$src" "$work/对照" "$n"
run_margin stops "$src" "$work/中止.csv"
diff -qr "$d/对照" "$work/对照"
cmp "$d/中止.csv" "$work/中止.csv"
run_margin slide "$src" "$work/滑移.csv" "$work/滑移曲线.csv"
cmp "$t/滑移.csv" "$work/滑移.csv"
cmp "$t/滑移曲线.csv" "$work/滑移曲线.csv"
(cd "$d";sha256sum --quiet -c SHA256SUMS)
echo "MATCH $mode"
