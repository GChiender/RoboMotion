#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGCHAIN_TRACING_V2=false LANGSMITH_TRACING=false
taskset -pc 24 $$ >/dev/null
t="$PWD/unit_tests/task_p30w_s2r_endtour/atlas"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
case "${1:-verify}" in
 red|green|regression)
 exec /usr/bin/python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root "$t" --task task_atlas --phase "$1" -- "$py" -B -m unittest discover -s "$t" -p "${2:-test*.py}" -v ;;
 run) "$py" -Bum s2r_endtour.atlas_run "${2:?new directory}" ;;
 score) "$py" -Bum s2r_endtour.atlas_audit "${2:?existing tables}" ;;
 verify)
 sha256sum --quiet -c "$t/SHA256SUMS"
 "$py" -B -m unittest discover -s "$t" -v
 "$py" -Bum s2r_endtour.atlas_verify ;;
 *) exit 2;;
esac
