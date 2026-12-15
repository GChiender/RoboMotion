#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
t="$PWD/unit_tests/task_p30w_s2r_impulse/sight"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" TRANSFORMERS_OFFLINE=1
case "${1:-verify}" in
 red|green|regression)
    exec /usr/bin/python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root "$t" --task task_sight --phase "$1" -- "$py" -B -m unittest discover -v -s "${2:-$t}" ;;
 raw)
    export OPENCV_OPENCL_RUNTIME=disabled
    prior=$PWD/unit_tests/task_p30w_s2r_jointpatrol/optic
    sha256sum --quiet -c "$prior/SHA256SUMS"
    ispy="$HOME/miniconda3/envs/isaaclab/bin/python"
    /usr/bin/python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root "$t" --task task_sight --phase regression -- "$ispy" -B -m unittest discover -v -s "$prior"
    tmp=$(mktemp -d)
    trap 'rm -rf -- "$tmp"' EXIT
    "$ispy" -B - "$tmp"/images <<'RAW'
from pathlib import Path
from s2r_jointpatrol.optic_run import main
import sys
main(Path(sys.argv[1]))
RAW
    diff -qr -x 报告.md "$prior/正式" "$tmp/images"
    echo 'MATCH 1433 original JPEG files and 707 optical pair rows';;
 verify)
    sha256sum --quiet -c "$t/SHA256SUMS"
    "$py" -B -m unittest discover -s "$t" -v
    tmp=$(mktemp -d)
    trap 'rm -rf -- "$tmp"' EXIT
    "$py" -Bu -m s2r_impulse.sight_run "$tmp/verify"
    diff -qr -x 报告.md "$tmp/verify" "$t/正式"
    echo 'MATCH sight';;
 *) exit 2;;
esac
