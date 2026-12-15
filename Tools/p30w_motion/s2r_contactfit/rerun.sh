#!/usr/bin/env bash
# Read archived records. All simulation outputs are written under a fresh directory.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
base="$HOME/Workspace/RoboDog/实验"
o="$base/P30W_仿真训练/手动双向三圈_20261212T100859Z"
ref="$o/视觉/跨步复核01"
a="$o/原厂策略闭环"
c="$base/P30W_运动采集/步控_20261212T022002_376950376Z"
raw="$base/P30W_动作整理/手动双向三圈_20261212T100859Z/主操作段_原频率.npz"
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
t="unit_tests/task_p30w_s2r_contactfit/main"
d="$a/收尾对齐01"
case ${1:-check} in
    restore) exec "$py" -B "$t/restore_local.py" "$o/备份" ;;
    check|simulate) ;;
    *) echo "rerun.sh [check|simulate|restore]" >&2;exit 2 ;;
esac
work=$(mktemp -d)
echo "独立复算 $work"
run_part(){
    local module=$1
    shift
    "$py" -B -m "s2r_contactfit.$module" "$@"
}
args=("$a/轮轴响应01/转向输入" "$raw" "$c/离线仿真/跨场同指令验证_01/输入" "$c/自动补录" "$o/转向模型" "$a/跨速接触01/跨速积分" "$o")
run_part settle "${args[@]}" "$work/分支"
run_part grid "${args[@]}" "$work"
if [[ ${1:-check} == simulate ]]; then
    run_part check_agent "$work/调度" "${WORKERS:-10}"
    diff -qr "$d/调度" "$work/调度"
else
    cp -a "$d/调度" "$work/调度"
fi
run_part audit "$o" "$work"
cmp "$d/调度复核.csv" "$work/调度复核.csv"
diff -qr "$d/分支" "$work/分支"
diff -qr -x grid.md "$d/邻域" "$work/邻域"
(cd "$d";sha256sum --quiet -c SHA256SUMS)
run_part catalog "$o" "$work/index.sqlite3"
run_part view "$o" "$work/view.html"
cmp "$work/index.sqlite3" "$t/本轮.sqlite3"
cmp "$work/view.html" "$t/巡检复核.html"
echo "MATCH ${1:-check}"
