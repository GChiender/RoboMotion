#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export root=$1 py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false
workers=$2;shift 2
[[ $root == /* && $workers =~ ^([1-9]|1[0-9]|20)$ && $# -gt 0 ]] || exit 2
mkdir -p "$root/日志"
for s in "$@";do
 [[ $s =~ ^V7(0[1-9]|[12][0-9]|3[0-2])$ ]] || exit 2
 for a in clean front rear both shadow still;do
 if [[ $a =~ ^(still|shadow)$ && ! $s =~ ^V(701|702|704|709|718|730)$ ]]; then continue; fi
 printf '%s %s\n' "$s" "$a";done
done | xargs -r -n2 -P"$workers" bash -uec '
 set -o noclobber
 f="$root/日志/${1}_${2}.log"
 [[ ! -e $f && ! -e "$root/试验/$2/4/ok/$1" ]] || exit 21
 rc=0
 "$py" -Bu -m s2r_frameguard.run "$root/试验" "$1" "$2" >"$f" 2>&1 || rc=$?
 echo "$rc" > "$f.rc"
 echo "$1 $2 $rc $(date -u +%T)"
 exit "$rc"' _
