#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
a="$PWD/unit_tests/task_p30w_s2r_endtour/main"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools"
source unit_tests/task_p30w_s2r_continuum/main/cpu.sh
root="$1"
[[ "$root" = /* && -d "$root" && ! -e "$root/full" && ! -e "$root/cut" ]] || exit 2
"$py" -B - "$a" <<'PY'
from s2r_endtour import timing
assert timing.load(timing.OUT/'来源.json')['prefix_equal']
print(timing.load(timing.OUT/'来源.json'),flush=True)
PY
bash "$a/run.sh" "$root" full V708 & first=$!
bash "$a/run.sh" "$root" cut V708 & short=$!
for j in $(seq 1 90);do
 test -e "$root/full/日志/normal_V708.log.rc" && break
 if grep -sq '^PREPARED 1' "$root/full/日志/normal_V708.log";then break;fi
 sleep 2
done
grep -sq '^PREPARED 1' "$root/full/日志/normal_V708.log" || exit 3
"$py" -B - <<'PY' | xargs -P 31 -n 1 bash "$a/run.sh" "$root" full
from s2r_endtour.source import PRIOR
from s2r_continuum.core import read
rows=[r for r in read(PRIOR/'评估/场景.csv') if r['arm']=='normal' and r['site']!='V708']
assert len(rows)==31
for r in sorted(rows,key=lambda r:(int(r['complete']),-int(r['first_ms']))): print(r['site'])
PY
wait "$first"
wait "$short"
date -u
