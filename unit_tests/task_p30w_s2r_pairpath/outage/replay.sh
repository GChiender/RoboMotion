#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
t="$PWD/unit_tests/task_p30w_s2r_pairpath/outage"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MUJOCO_GL=egl LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false
case ${1:-verify} in
 red|green|regression) exec /usr/bin/python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root "$t" --task task_outage --phase "$1" -- "$py" -B -m unittest discover -v -s "${2:-$t}";;
 verify)
   sha256sum --quiet -c "$t/SHA256SUMS"
   sha256sum --quiet -c "$t/原件.sha256"
   "$py" -B -m unittest discover -v -s "$t"
   tmp=$(mktemp -d -p "$t")
   trap 'rm -r -- "$tmp"' EXIT
   "$py" -B -m s2r_pairpath.outage_score "$tmp/check"
   diff -qr "$tmp/check" "$t/正式"
   echo 'MATCH outage';;
 simulate)
   root=${2:?new folder}
   mkdir "$root"
   root=$(realpath "$root")
   for job in edge10 burst front both rear freeze;do
      for site in V701 V702 V704 V709 V718 V730;do
        "$py" -Bu -m s2r_pairpath.outage_run "$root" "$job" "$site"
      done
   done
   for job in burst both;do
      for site in V701 V702 V704 V709 V718 V730;do
        "$py" -Bu -m s2r_pairpath.outage_follow "$root" "$job" "$site"
      done
   done
   "$py" -B -m s2r_pairpath.outage_score "$root/复算" "$root"
   diff -qr "$root/复算" "$t/正式"
   echo 'MATCH full physics';;
 run) exec "$py" -Bu -m s2r_pairpath.outage_score "${2:?new output required}";;
 *) exit 2;;
esac
