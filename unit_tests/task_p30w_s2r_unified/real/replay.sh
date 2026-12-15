#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
t=task_p30w_s2r_unified
q="$PWD/unit_tests/$t/real"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENCV_OPENCL_RUNTIME=disabled CUDA_VISIBLE_DEVICES=
case ${1:-verify} in
 red|green|regression)
    testdir=$q
    if [[ $1 = regression ]]; then
        py="$HOME/miniconda3/envs/isaaclab/bin/python"
        testdir="$PWD/unit_tests/task_p30w_s2r_frameguard/real"
    fi
    exec /usr/bin/python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root "$q" --task "$t" --phase "$1" -- "$py" -B -m unittest discover -v -s "$testdir";;
 run)
    out=${2:?new output directory}
    mkdir -- "$out"
    "$py" -Bu -m s2r_unified.real_run "$out/正式" "$out/长周期"
    "$py" -Bu -m s2r_unified.real_lanes "$out/单路复核";;
 verify)
    sha256sum --quiet -c "$q/SHA256SUMS"
    "$py" -B -m unittest discover -v -s "$q"
    tmp=$(mktemp -d)
    trap 'rm -rf -- "$tmp"' EXIT
    "$py" -Bu -m s2r_unified.real_run "$tmp/out" "$tmp/long"
    diff -qr -x 报告.md "$q/正式" "$tmp/out"
    diff -qr "$q/长周期" "$tmp/long"
    "$py" -Bu -m s2r_unified.real_lanes "$tmp/supplement"
    diff -qr "$q/单路复核" "$tmp/supplement"
    echo 'MATCH real';;
 *) exit 2;;
esac
