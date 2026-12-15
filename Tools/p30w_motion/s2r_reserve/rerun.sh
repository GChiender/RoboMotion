#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
x=$PWD/unit_tests/task_p30w_s2r_reserve/main
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
mode=${1:-check}
case "$mode" in
 list|patrol|site) exec "$py" -B -m s2r_reserve.single "$@" ;;
 restore) exec "$py" -Bu -m s2r_reserve.restore "$o/备份" ;;
 check|simulate|jpeg) ;;
 *) echo 'rerun.sh list | patrol N411 | site N411 brake | check | simulate | jpeg | restore' >&2; exit 2 ;;
esac
tmp=$(mktemp -d)
echo "$tmp"
if [[ $mode == jpeg ]];then
 "$py" -Bu -m s2r_reserve.check_rgb "$tmp/实图"
 for f in 原图逐帧 原图汇总;do cmp "$tmp/实图/$f.csv" "$x/实图/$f.csv";done
 echo 'MATCH jpeg'
 exit 0
fi
"$py" -Bu -m s2r_reserve.layouts "$tmp/地图"
diff -qr "$tmp/地图" "$x/地图"
"$py" -Bu -m s2r_reserve.learn "$tmp/训练组" 10
diff -qr "$tmp/训练组" "$x/训练组"
root=$x
if [[ $mode == simulate ]]; then
 root=$tmp
 "$py" -Bu -m s2r_reserve.experiment "$tmp" "$tmp/三组" 18
 "$py" -Bu -m s2r_reserve.transfer "$tmp" "$tmp/轮地" 12
 for k in 三组 轮地;do
  for item in 验证前冻结 回执;do cmp "$tmp/$k/$item.json" "$x/$k/$item.json";done
 done
fi
"$py" -Bu -m s2r_reserve.review "$root" "$root/三组" "$tmp/核验" 12
"$py" -Bu -m s2r_reserve.review "$root" "$root/轮地" "$tmp/压力" 8 stress
diff -qr "$tmp/核验" "$x/核验"
diff -qr "$tmp/压力" "$x/压力"
 "$py" -Bu -m s2r_reserve.clock "$x/../fast/正式" "$x" "$tmp/排队"
 diff -qr "$tmp/排队" "$x/排队"
 "$py" -B -m s2r_reserve.single list | cmp - "$x/环境目录.csv"
echo "MATCH $mode"
