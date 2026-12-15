#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false MUJOCO_GL=egl
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_newaisle"
q="$u/main"
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
job(){ "$py" -Bu -m "s2r_newaisle.$1" "${@:2}"; }
mode=${1:-summary}
case "$mode" in
 summary) cat "$q/新通道.md";;
 shift) shift;job shift "$@";;
 replay-queue|dispatch|missing-test) shift;job agent "$mode" "$@";;
 prior) shift;exec bash Tools/p30w_motion/s2r_impulse/replay.sh "$@";;
 grip|texture|closed) shift;exec bash "$u/$mode/replay.sh" "$@";;
 verify) "$py" -B "$q/verify.py" --local;;
 restore) job recover restore "$o";;
 design) job design 4;;
 atlas)
   "$py" -B - "$q" <<'PY'
from s2r_newaisle.atlas import render
from pathlib import Path
import sys
p=Path(sys.argv[1])
if render(p)!=(p/'巡检地图.html').read_text():raise ValueError('different map')
print('MATCH 32 maps')
PY
   ;;
 check)
    n=${2:-6}
    [[ $n =~ ^([1-9]|1[0-2])$ ]] || exit 2
    work=$(mktemp -d)
    trap 'rm -r -- "$work"' EXIT
    ln -s "$q/试验" "$work/试验"
    job assess "$q/试验" "$work/巡检" "$n"
    job distances "$work"
    job boundary "$q" "$work/巡检"
    diff -qr "$q/巡检" "$work/巡检"
    echo "MATCH 96 trials + 3 time controls";;
 simulate)
    [[ -n ${2:-} && ! -e $2 && ! -L $2 ]] || exit 2
    n=${3:-6}
    [[ $n =~ ^([1-9]|1[0-2])$ ]] || exit 2
    mkdir "$2"
    export dest=$(realpath "$2") py
    cp "$q/新布局.json" "$dest/"
    printf '%s\n' V{701..732} | xargs -n1 -P"$n" bash -eu -c '
       for a in 0 4 5.5;do "$py" -Bu -m s2r_newaisle.trial "$dest/试验" "$a" "$1";done' _
    for a in 0 4 5.5;do job offset "$dest/边界" "$a";done
    job assess "$dest/试验" "$dest/巡检" "$n"
    job distances "$dest"
    job boundary "$dest" "$dest/巡检"
    diff -qr "$q/巡检" "$dest/巡检";;
 *) echo 'summary | shift start NEW_PATH | dispatch V701 | replay-queue V721 V703 | missing-test V701 V703 | prior | design | grip | texture | closed | atlas | verify | restore | check | simulate /absolute/new/path' >&2;exit 2;;
esac
