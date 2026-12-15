#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
u="$PWD/unit_tests/task_p30w_s2r_prefix/past"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
sha256sum --quiet -c "$u/SHA256SUMS"
case "${1:-verify}" in
 verify)
   "$py" -B -m unittest discover -v -s "$u"
   temp=$(mktemp -d "$u/复算.XXXXXXXX")
   trap 'rm -r -- "$temp"' EXIT
   "$py" -B -m s2r_prefix.past_audit "$temp/正式"
   diff -qr "$u/正式" "$temp/正式"
   echo "MATCH past";;
 run)
   "$py" -B -m s2r_prefix.past_audit "${2:?new output directory}"
   diff -qr "$u/正式" "$2";;
 *) exit 2;;
esac
