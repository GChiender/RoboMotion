#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
t=task_p30w_s2r_gapstudy
q="$PWD/unit_tests/$t/real"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENCV_OPENCL_RUNTIME=disabled CUDA_VISIBLE_DEVICES=
case ${1:-verify} in
 red|green|regression)
    d="$q"
    if [[ $1 = regression ]]; then d="$PWD/unit_tests/task_p30w_s2r_unified/real"; fi
    exec /usr/bin/python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root "$q" --task "$t" --phase "$1" -- "$py" -B -m unittest discover -v -s "$d";;
 run)
    "$py" -Bu -m s2r_gapstudy.real_run "${2:?new output directory}";;
 verify)
    sha256sum --quiet -c "$q/SHA256SUMS"
    "$py" -B -m unittest discover -v -s "$q"
    tmp=$(mktemp -d)
    trap 'rm -rf -- "$tmp"' EXIT
    "$py" -Bu -m s2r_gapstudy.real_run "$tmp/out"
    diff -qr -x 报告.md "$q/正式" "$tmp/out"
    /usr/bin/python3 -B "$q/audit.py" >"$tmp/audit.json"
    cmp "$tmp/audit.json" "$q/summary.json"
    echo 'MATCH real';;
 *) exit 2;;
esac
