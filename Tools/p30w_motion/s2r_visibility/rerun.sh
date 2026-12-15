#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
u=$PWD/unit_tests/task_p30w_s2r_visibility/main
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
mode=${1:-check}
case "$mode" in
 list|patrol) exec "$py" -B -m s2r_visibility.directory "$@" ;;
 site) shift;exec "$py" -B -m s2r_visibility.single "$@" ;;
 restore) exec "$py" -Bu -m s2r_visibility.restore "$o/备份" ;;
 check|simulate|jpeg) ;;
 *) echo 'rerun.sh list | patrol MAP_ID | site M301 mask | check | simulate | jpeg | restore' >&2; exit 2 ;;
esac
tmp=$(mktemp -d)
echo "$tmp"
if [[ $mode == jpeg ]];then
 "$py" -Bu -m s2r_visibility.jpeg "$tmp/实图"
 for f in 原图逐帧 原图汇总;do cmp "$tmp/实图/$f.csv" "$u/实图/$f.csv";done
 echo '原始图像判定一致，实测耗时另计。'
 exit 0
fi
"$py" -Bu -m s2r_visibility.rooms "$tmp/地图"
diff -qr "$tmp/地图" "$u/地图"
root=$u
if [[ $mode == simulate ]];then
 root=$tmp
 "$py" -Bu -m s2r_visibility.run "$root/地图" "$root/双组" 16
 cmp "$root/双组/回执.json" "$u/双组/回执.json"
fi
"$py" -Bu -m s2r_visibility.audit "$tmp/地图" "$root/双组" "$tmp/核验" 12
diff -qr "$tmp/核验" "$u/核验"
"$py" -Bu -m s2r_visibility.native "$u/实图" "$tmp/原时序"
diff -qr "$tmp/原时序" "$u/原时序"
echo "MATCH $mode"
