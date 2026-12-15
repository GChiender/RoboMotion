#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
t=$PWD/unit_tests/task_p30w_s2r_driveclock/patrol
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false MUJOCO_GL=egl
op=${1:-verify}
case "$op" in
  red|green|regression)
    exec /usr/bin/python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root "$t" --task task_patrol --phase "$1" -- "$py" -B -m unittest discover -v -s "${2:-$t}" ;;
  worker) exec "$py" -Bu -m s2r_driveclock.patrol "${@:2}" ;;
  verify|check|simulate) ;;
  *) echo "verify | check RAW_DIRECTORY | simulate [NEW_DIRECTORY] [1-6]" >&2; exit 2 ;;
esac
sha256sum --quiet -c "$t/SHA256SUMS"
"$py" -B -m unittest discover -v -s "$t"
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
if [[ $op == simulate ]];then
  jobs=${3:-6}
  [[ $jobs =~ ^[1-6]$ ]]
  if [[ -n ${2:-} ]];then
    mkdir -- "$2"
    root=$(realpath "$2")
  else
    root=$(mktemp -d)
  fi
  echo "raw data at $root"
  mkdir "$root/log"
  printf "%s\n" 603 610 615 $(seq 601 632|grep -Ev '603|610|615') |
    xargs -P"$jobs" -n1 bash -eu -c '
      k=K$3
      bash "$1/replay.sh" worker "$2" "$k" >"$2/log/$k.txt" 2>&1
      tail -1 "$2/log/$k.txt"
    ' _ "$t" "$root"
elif [[ $op == check ]];then
  root=$(realpath "${2:?need existing raw directory}")
  [[ -d $root/ok ]]
fi
source_dir="$t/精简记录"
if [[ $op != verify ]];then
  (cd "$root" && sha256sum --quiet -c "$t/原始档.sha256")
  "$py" -Bu -m s2r_driveclock.patrol_tables collect "$root" "$tmp/proof"
  diff -qr "$source_dir" "$tmp/proof"
  source_dir="$tmp/proof"
fi
"$py" -Bu -m s2r_driveclock.patrol_tables report "$source_dir" "$tmp/result"
diff -qr -x 报告.md "$t/正式" "$tmp/result"
echo "MATCH $op"
