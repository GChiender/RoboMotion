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
t=unit_tests/task_p30w_s2r_horizon/main
case "${1:-check}" in
    restore) exec "$py" -B "$t/restore_local.py" "$o/备份";;
    check|simulate) ;;
    *) echo "rerun.sh [check|simulate|restore]" >&2;exit 2;;
esac
q=$(mktemp -d)
echo "独立复算 $q"
run_horizon_module(){
    local name=$1
    shift
    "$py" -B -m "s2r_horizon.$name" "$@"
}
n=${WORKERS:-10}
[[ "$n" =~ ^([1-9]|1[0-9]|2[0-4])$ ]] || exit 2
src="$ref/任务"
if [[ ${1:-check} == simulate ]]; then
    src="$q/任务"
    run_horizon_module trials "$o" "$src" "$n"
    diff -qr "$ref/任务" "$src"
fi
run_horizon_module review "$o" "$src" "$q/核验" "$n"
run_horizon_module compare "$q/核验" "$q/对照"
run_horizon_module dwell "$o" "$q/停车"
run_horizon_module tail "$a/轮轴响应01/转向输入" "$raw" "$c/离线仿真/跨场同指令验证_01/输入"   "$c/自动补录" "$o/转向模型" "$a/跨速接触01/跨速积分" "$o" "$q/余转互换"
for folder in 核验 对照 停车 余转互换; do
    diff -qr "$ref/$folder" "$q/$folder"
done
run_horizon_module reasons "$o" "$q/报警.csv"
cmp "$t/报警.csv" "$q/报警.csv"
echo "核验、对照、停车、余转与独立报警复核一致"
