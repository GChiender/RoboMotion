#!/usr/bin/env bash
# Only archived files and local simulated observations are used.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
root=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
vis=$root/视觉
base=$vis/停车定位01
existing=$vis/定位更新01
args=("$root/备份/全场母源.npz" "$vis/动静切换01" "$vis/本台图像时序01" "$vis/独立滑移01" "$base")
command=${1:-check}
temp=$(mktemp -d)
echo "本地复验结果 $temp"
run(){
    local module=$1
    shift
    "$HOME/miniconda3/envs/p30-sim2sim/bin/python" -B -m "s2r_provenance.$module" "$@"
}
case "$command" in
  check) source_dir=$existing ;;
  simulate)
    source_dir=$temp/新场
    mkdir "$source_dir"
    run trials "${args[@]}" "$source_dir/冻结" fault 13
    run trials "${args[@]}" "$source_dir/典型" clean 10
    run supplement "${args[@]}" "$source_dir/恢复" 16
    run extension "${args[@]}" "$source_dir/扩展" 18 ;;
  *) echo '参数应为 check 或 simulate'; exit 2 ;;
esac
run audit "${args[@]}" "$source_dir" 12 "$temp/全量复核"
run replay "$base" "$source_dir" "$temp/前缀"
run rollup "$base" "$temp" "$temp/逐环境.csv"
for rel in 全量复核/{任务,回执,复位,点检}.csv 前缀/{正常窗口,抖动}.csv 逐环境.csv;do
    cmp "$existing/$rel" "$temp/$rel"
done
echo '160 次闭环的 7 张结果表逐字节相同'
