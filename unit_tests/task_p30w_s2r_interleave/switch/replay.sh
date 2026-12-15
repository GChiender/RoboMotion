#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" MUJOCO_GL=disable HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGCHAIN_TRACING_V2=false LANGSMITH_TRACING=false
t="$PWD/unit_tests/task_p30w_s2r_interleave/switch"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
taskset -pc 16-20 $$ >/dev/null
if [[ -e "$t/SHA256SUMS" ]];then sha256sum --quiet -c "$t/SHA256SUMS";fi
case ${1:-verify} in
 tests) "$py" -B -m unittest discover -v -s "$t" ;;
 run)
  [[ -n ${2:-} && ! -e $2 && ! -L $2 ]] || exit 2
  mkdir "$2"
  "$py" -Bu -m s2r_interleave.switch_tape "$2/work"
  "$py" -Bu -m s2r_interleave.switch_run "$2/work" "$2/out";;
 verify)
  "$py" -B -m unittest discover -v -s "$t"
  tmp=$(mktemp -d -p "$t")
  trap 'rm -r -- "$tmp"' EXIT
  bash "$t/replay.sh" run "$tmp/verify"
  diff -qr "$tmp/verify/out" "$t/正式"
  "$py" -B "$t/check.py"
  echo 'MATCH switch';;
 *) exit 2;;
esac
