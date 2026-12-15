#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
u="$PWD/unit_tests/task_p30w_s2r_refuge"
q="$u/main"
o=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z
job(){ "$py" -Bu -m "s2r_refuge.$1" "${@:2}"; }
mode=${1:-check}
case "$mode" in
    list) "$py" -B - "$u/layout/正式/布局.csv" <<'PY'
import csv,sys
from pathlib import Path
def read(p):
    with open(p,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
prior=read('unit_tests/task_p30w_s2r_reserve/main/环境目录.csv')
new=read(sys.argv[1])
rows=prior+[dict(r,source='视觉/通道避让01/layout/正式/地图.json') for r in new]
assert len(rows)==len({r['grid_cm'] for r in rows})==len({r['site'] for r in rows})==256
w=csv.DictWriter(sys.stdout,['site','label','family','grid_cm','source'],extrasaction='ignore',lineterminator='\n')
w.writeheader()
w.writerows(rows)
PY
        ;;
    routes) cat "$q/核验/路线.csv";;
    site) [[ $# == 3 && $2 =~ ^R5[0-9][0-9]$ && $3 =~ ^(direct|avoid)_(clear|plus|minus|left|right)$ ]] || exit 3
        job replay "$2" "$3";;
    dispatch) shift; job decision "$@";;
    fleet) exec bash "$u/fleet/replay.sh" "${2:-restore}";;
    atlas) tmp=$(mktemp -d);job atlas "$tmp/巡检场景目录.html";cmp "$tmp/巡检场景目录.html" "$q/巡检场景目录.html";job bounds "$tmp/航向余量.csv";cmp "$tmp/航向余量.csv" "$q/航向余量.csv";echo "MATCH atlas";;
    layout|optic|wheel|fault|view) exec bash "$u/$mode/replay.sh";;
    restore) job archive restore "$o";;
    check|simulate|repeat)
        tmp=$(mktemp -d)
        echo "$tmp"
        root=$q
        case "$mode" in
            simulate)
                root=$tmp
                job study "$root/巡检" 20
                job legacy "$root/旧图"
                for d in 巡检 旧图;do for f in 设计 回执;do cmp "$root/$d/$f.json" "$q/$d/$f.json";done;done;;
            repeat) job replay batch "$tmp/抽查.json";cmp "$tmp/抽查.json" "$q/抽查.json";echo "MATCH $mode";exit 0;;
        esac
        job audit "$root" "$tmp/核验" 20
        job verdict "$root" "$tmp/核验"
        diff -qr "$tmp/核验" "$q/核验"
        echo "MATCH $mode";;
    *) echo 'rerun.sh list | routes | dispatch R501 | site R501 avoid_plus | check | simulate | repeat | restore | fleet [simulate] | atlas | layout | optic | wheel | fault | view' >&2;exit 2;;
esac
