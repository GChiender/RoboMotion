#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
d=$PWD/unit_tests/task_p30w_s2r_impulse/hold
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false MUJOCO_GL=egl
op=${1:-verify}
case "$op" in
 red|green|regression)
    exec /usr/bin/python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root "$d" --task task_hold --phase "$op" -- "$py" -B -m unittest discover -v -s "${2:-$d}" ;;
 run) exec "$py" -Bu -m s2r_impulse.hold_run "${2:?new output required}" ;;
 verify) ;;
 *) exit 2 ;;
esac
sha256sum --quiet -c "$d/SHA256SUMS"
"$py" -B -m unittest discover -v -s "$d"
out=$(mktemp -d)
trap 'rm -r -- "$out"' EXIT
"$py" -Bu -m s2r_impulse.hold_run "$out/data"
diff -qr -x 报告.md "$d/正式" "$out/data"
echo 'MATCH hold'
