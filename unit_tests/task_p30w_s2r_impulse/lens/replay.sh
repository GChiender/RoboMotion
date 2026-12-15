#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
p=$PWD/unit_tests/task_p30w_s2r_impulse
t=$p/lens
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
case ${1:-verify} in
red|green|regression) exec /usr/bin/python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root "$t" --task task_lens --phase "$1" -- "$py" -B -m unittest discover -s "${2:-$t}" -v ;;
verify|preview)
    if [[ ${1:-verify} == verify ]];then sha256sum --quiet -c "$t/SHA256SUMS";fi
    out=$(mktemp -d)
    trap 'rm -rf -- "$out"' EXIT
    "$py" -B -m unittest discover -v -s "$t"
    "$py" -B -m s2r_impulse.lens_source "$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/交付余量01/stamp/原帧.csv" "$p/sight/正式/同帧.csv" "$out/list.csv"
    cmp "$t/正式/帧索引.csv" "$out/list.csv"
    "$py" -B "$t/check_frames.py"
    ln -s "$p/sight" "$out/sight";ln -s "$t" "$out/lens";ln -s "$p/main/整段" "$out/整段"
    "$py" -Bu -m s2r_impulse.lens "$out" "$out/result.html"
    echo "b8b28acd1acbac326b487b42b36b8595430785e6d0c2e88d03fd3acd4bc0ed97  $out/result.html" | sha256sum --quiet -c -
    node "$t/browser.mjs" "$out/result.html" "${2:-$out}";;
*) exit 2;;
esac
