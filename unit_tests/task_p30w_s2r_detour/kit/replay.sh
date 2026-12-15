#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
d="$PWD/unit_tests/task_p30w_s2r_detour/kit"
code="$PWD/Tools/p30w_motion/s2r_detour"
case "${1:-check}" in
 check) sha256sum --quiet -c "$d/SHA256SUMS";;
 run) ;;
 *) echo 'replay.sh [check|run]' >&2;exit 2;;
esac
/usr/bin/python3 -IB - "$code" "$d" "${1:-check}" <<'PY'
import os,sys,tempfile,json
from pathlib import Path
code,d=map(Path,sys.argv[1:3])
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:3])
sys.path.insert(0,str(code))
from kit_seed import verify
from kit_build import check,sha
from kit_execute import execute_trial
from kit_trial import TRACE,ACCEPT
base,wheels=verify(d/'local')
check(len(base)==32 and len(wheels)==49,'unexpected base')
expected=d/'正式'
proof=json.loads((expected/'无原环境.json').read_text())
check(proof['acceptance']==ACCEPT and proof['checksums']['trace']==TRACE,'wrong result')
if sys.argv[3]=='run':
    with tempfile.TemporaryDirectory(dir=d/'local') as tmp:
        root=Path(tmp)/'results'
        execute_trial(d/'local',root)
        for name in ['无原环境.json','缺件.csv','安装结果.csv']:
            check(sha(root/name)==sha(expected/name),'changed result '+name)
print('MATCH 32 base archives, 49 wheels, 305 supplement files and N415 verification')
PY
