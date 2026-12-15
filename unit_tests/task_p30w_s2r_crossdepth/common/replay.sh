#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
t="$PWD/unit_tests/task_p30w_s2r_crossdepth/common"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MUJOCO_GL=egl LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false
case ${1:-verify} in
 red|green|regression) exec /usr/bin/python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root "$t" --task task_common --phase "$1" -- "$py" -B -m unittest discover -v -s "${2:-$t}";;
 verify)
   sha256sum --quiet -c "$t/SHA256SUMS"
   sha256sum --quiet -c "$t/原件.sha256"
   "$py" -B -m unittest discover -v -s "$t"
   tmp=$(mktemp -d -p "$t")
   trap 'rm -r -- "$tmp"' EXIT
   "$py" -B -m s2r_crossdepth.common_score "$tmp/check"
   diff -qr "$tmp/check" "$t/正式"
   echo 'MATCH common';;
 simulate)
   root=${2:?new folder}
   mkdir "$root"
   root=$(realpath "$root")
   for job in all_old front_old pair_old expired_old all_guard front_guard clean_guard short_guard short_old total_old total_guard clean_old pair_guard expired_guard;do
      "$py" -Bu -m s2r_crossdepth.common_run "$root" "$job"
   done
   for job in all_guard total_guard front_guard short_guard expired_guard expired_old;do
      "$py" -Bu -m s2r_crossdepth.common_extend "$root" "$job"
   done
   "$py" -B -m s2r_crossdepth.common_score "$root/复算" "$root"
   diff -qr "$root/复算" "$t/正式"
   echo 'MATCH full physics';;
 run) exec "$py" -Bu -m s2r_crossdepth.common_score "${2:?new output required}";;
 *) exit 2;;
esac
