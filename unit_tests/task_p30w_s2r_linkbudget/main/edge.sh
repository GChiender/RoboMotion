#!/usr/bin/env bash
set -euo pipefail
export root=$1 py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
[[ "$root" = /* && $2 =~ ^([1-9]|1[0-8])$ ]] || exit 2
mkdir -p "$root/日志"
"$py" -B -c 'from s2r_linkbudget.trial import JOBS as JOBS
from sys import argv
for s,k in JOBS:
 if k=="pauseC" and (len(argv)==1 or s in argv[1:]):print(s,k)' "${@:3}" | xargs -r -n2 -P"$2" bash -uec '
 set -o noclobber
 f="$root/日志/${1}_${2}.log"
 [[ ! -e $f && ! -e "$root/试验/$2/4/ok/$1" ]] || exit 21
 rc=0
 "$py" -Bu -m s2r_linkbudget.boundary "$root/试验" "$1" "$2" >"$f" 2>&1 || rc=$?
 echo "$rc" > "$f.rc"
 echo "$1 $2 $rc $(date -u +%T)"
 exit "$rc"' _
