#!/usr/bin/env bash
# Read archived records. All simulation outputs are written under a fresh directory.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
base="$HOME/Workspace/RoboDog/实验"
o="$base/P30W_仿真训练/手动双向三圈_20261212T100859Z"
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
d="$o/视觉/停车航向01"
mode=${1:-check}
case "$mode" in
 restore) exec "$py" -B -m s2r_arrival.restore "$o/备份" ;;
 check|simulate) ;;
 *) echo "Usage: $0 [check|simulate|restore]" >&2;exit 2 ;;
esac
arrival_run(){
 local module="$1"
 shift
 "$py" -B -m "s2r_arrival.$module" "$@"
}
n=${WORKERS:-12}
[[ "$n" =~ ^([1-9]|1[0-9]|20)$ ]] || exit 2
work=$(mktemp -d)
echo "Working in $work"
(cd "$d";sha256sum --quiet -c SHA256SUMS)
arrival_run train "$o" "$work/训练"
diff -qr "$d/训练" "$work/训练"
src="$d"
if [[ "$mode" == simulate ]];then
 src="$work"
 arrival_run batch "$o" "$work/训练" "$work/提前修正" predict "$n"
 arrival_run batch "$o" "$work/训练" "$work/停车补偿" hold "$n"
 arrival_run pulse "$o" "$work/训练" "$work/限时补偿" "$n"
 arrival_run fresh "$o" "$work/训练" "$work/双地面" "$n"
 arrival_run extend "$o" "$work/训练" "$work/双地面" "$d/long" "$work/补测" "$n"
 for dir in 提前修正 停车补偿 限时补偿 双地面 补测;do diff -qr "$d/$dir" "$work/$dir";done
fi
for dir in 提前修正 停车补偿 限时补偿;do
 audit="${dir:0:2}核验"
 arrival_run evaluate "$o" "$work/训练" "$src/$dir" "$work/$audit" "$n"
 diff -qr "$d/$audit" "$work/$audit"
done
arrival_run fresh_check "$o" "$work/训练" "$src/双地面" "$work/双核验" "$n"
arrival_run extra_check "$o" "$work/训练" "$src/双地面" "$d/long" "$src/补测" "$work/补核验" "$n"
for audit in 双核验 补核验;do diff -qr "$d/$audit" "$work/$audit";done
arrival_run summary "$o" "$d" "$work/对比"
diff -qr "$d/对比" "$work/对比"
echo "MATCH $mode"
