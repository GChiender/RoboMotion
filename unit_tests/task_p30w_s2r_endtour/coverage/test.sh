#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 0-3 /usr/bin/python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root "$PWD" --task audit --phase "$1" -- /usr/bin/python3 -B -m unittest discover -v -s unit_tests/audit -p "${2:-test_*.py}"
