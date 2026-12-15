#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export root=$1 py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false
[[ $root == /* && $2 =~ ^([1-9]|1[0-2])$ ]] || exit 2
mkdir -p "$root/持续日志"
( for s in V701 V702 V704 V709 V718 V730;do echo "normal $s";done
  for s in V707 V717;do echo "retry $s";done
  for s in V{701..732};do echo "late $s";done ) |
 xargs -P"$2" -n2 bash -uec '
 set -o noclobber
 f="$root/持续日志/${2}_${1}.log"
 [[ ! -e $f ]] || exit 21
 rc=0
 "$py" -Bu -m s2r_frameguard.dwell "$root/持续" "$1" "$2" >"$f" 2>&1 || rc=$?
 echo "$rc" > "$f.rc"
 echo "$1 $2 $rc $(date -u +%T)"
 exit "$rc"' _
