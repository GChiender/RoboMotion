#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
t="$PWD/unit_tests/task_p30w_s2r_watch/pack"
a="$PWD/Tools/p30w_motion/s2r_watch"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
src=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/备份
case "${1:-check}" in
 run)
   "$py" -IBu - "$t" "$src" "$a/pack_replay.py" <<'PY'
import json,os,sys,shutil,subprocess,tempfile
from pathlib import Path
t,src,app=map(Path,sys.argv[1:])
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:3])
with tempfile.TemporaryDirectory(dir=t) as d:
    home=Path(d)
    script=home/'pack_replay.py'
    shutil.copyfile(app,script)
    result=home/'out.json'
    subprocess.run([sys.executable,'-IBu',str(script),str(src),str(t/'local'),str(result)],
                   cwd=home,env={'PATH':'/usr/bin:/bin','LC_ALL':'C.UTF-8'},check=True)
    expected=t/'正式/隔离验证.json'
    if expected.exists():
        if result.read_bytes()!=expected.read_bytes():
            raise RuntimeError('mismatched acceptance')
    else:
        with expected.open('xb') as dest:dest.write(result.read_bytes())
    print('MATCH N415')
PY
   ;;
 check) sha256sum --quiet -c "$t/SHA256SUMS"; "$py" -IB "$t/check.py";;
 *) echo 'replay.sh [check|run]' >&2;exit 2;;
esac
