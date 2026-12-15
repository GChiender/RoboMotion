#!/usr/bin/env bash
# Offline only. All output paths are fresh, no robot or cloud APIs.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
ref=$o/视觉/到位策略01
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
case "${1:-check}" in
    restore) exec "$py" -B unit_tests/task_p30w_s2r_mission/main/restore_local.py "$o/备份";;
    check|simulate) ;;
    *) echo "rerun.sh [check|simulate|restore]" >&2;exit 2;;
esac
q=$(mktemp -d)
echo "本次输出 $q"
run_mission_check(){
    local module=$1
    shift
    "$py" -B -m "s2r_mission.$module" "$@"
}
n=${WORKERS:-8}
[[ "$n" =~ ^([1-9]|1[0-9]|2[0-4])$ ]] || exit 2
src=$ref
if [[ ${1:-check} == simulate ]]; then
    src=$q
    run_mission_check branch "$o" "$q/物理分支" "$n"
fi
run_mission_check fit "$src/物理分支" "$q/训练"
cmp "$ref/训练/policy.npz" "$q/训练/policy.npz"
# Check a freshly fitted model against the locked original and replay all decisions.
if [[ $src == "$q" ]]; then
    run_mission_check missions "$o" "$q/训练" "$q/闭环" "$n"
    run_mission_check link "$o" "$q" "$q/失联" "$n"
    run_mission_check longstop "$o" "$q" "$q/停车延长" "$n"
    run_mission_check cuts "$o" "$q" "$q/干预截断" "$n"
    cmp "$ref/停车延长/延长.csv" "$q/停车延长/延长.csv"
    cmp "$ref/干预截断/截断.csv" "$q/干预截断/截断.csv"
fi
run_mission_check recheck_local "$o/视觉/停车定位01" "$src" "$q/分支核验"
run_mission_check audit "$o" "$q/训练" "$src/闭环" "$q/复核" "$n"
run_mission_check results "$q/复核" "$q/对照"
run_mission_check link_check "$o" "$src" "$src/失联" "$q/心跳复核.csv" "$n"
for f in "$q"/{分支核验,复核,对照,训练}/*.csv "$q/心跳复核.csv"; do
    cmp "$ref/${f#"$q"/}" "$f"
done
echo "分支、训练、任务对照与心跳记录均一致"
