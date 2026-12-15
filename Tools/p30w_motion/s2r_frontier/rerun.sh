#!/usr/bin/env bash
# Read archived records. All simulation outputs are written under a fresh directory.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
base="$HOME/Workspace/RoboDog/实验"
o="$base/P30W_仿真训练/手动双向三圈_20261212T100859Z"
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
t=unit_tests/task_p30w_s2r_frontier/main
d="$o/视觉/巡检新图01"
p="$o/视觉/接近串联01"
mode=${1:-check}
case "$mode" in
 restore) "$py" -B "$t/restore_local.py" "$o/备份"; exec "$py" -B -m s2r_frontier.bundle restore "$o" "$t" ;;
 check|simulate|policy|combine) ;;
 *) echo "Usage: $0 [check|simulate|policy|combine|restore]" >&2;exit 2 ;;
esac
frontier_run(){
 local module="$1"
 shift
 "$py" -B -m "s2r_frontier.$module" "$@"
}
n=${WORKERS:-12}
[[ "$n" =~ ^([1-9]|1[0-9]|2[0-4])$ ]] || exit 2
work=$(mktemp -d)
echo "Working in $work"
src="$d"
if [[ $mode == combine || $mode == policy ]];then
 src="$p"
 if [[ $mode == combine ]];then
  src="$work"
  frontier_run terminal "$o" "$src/policy" "$n"
  frontier_run transfer "$o" "$src/screen" "$n"
  for sub in policy screen;do diff -qr "$src/$sub" "$p/$sub";done
 fi
 frontier_run check_policy "$o" "$src/policy" "$work/联合" "$n"
 frontier_run transfer_score "$o" "$src/screen" "$work/迁移核验" "$n"
 for sub in 联合 迁移核验;do diff -qr "$work/$sub" "$p/$sub";done
 (cd "$p";sha256sum --quiet -c SHA256SUMS)
 echo "MATCH $mode";exit 0
fi
if [[ $mode == simulate ]];then
 src="$work"
 for sub in 历史 新图;do frontier_run batch "$o" "$src/$sub" "$sub" "$n";done
 frontier_run surface "$o" "$src/摩擦" 6
 frontier_run material "$o" "$src/同长" 6
 for sub in 历史 新图 摩擦 同长;do diff -qr "$d/$sub" "$src/$sub";done
fi
frontier_run map_verify "$o" "$work/geometry"
for f in 静态复核 逐段;do cmp "$work/geometry/$f.csv" "$d/$f.csv";done
for sub in 历史 新图;do
 frontier_run audit "$o" "$src/$sub" "$work/${sub}核验" "$n"
 diff -qr "$work/${sub}核验" "$d/${sub}核验"
done
frontier_run loss "$o" "$src" "$work/摩擦核验"
frontier_run pairs "$o" "$src" "$work/复核" "$n"
frontier_run arrival "$src" "$work/到位.csv"
for sub in 复核 摩擦核验;do diff -qr "$work/$sub" "$d/$sub";done
cmp "$work/到位.csv" "$d/到位.csv"
(cd "$d";sha256sum --quiet -c SHA256SUMS)
echo "MATCH $mode"
