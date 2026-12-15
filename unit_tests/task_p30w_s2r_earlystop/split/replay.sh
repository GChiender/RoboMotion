#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
t="$PWD/unit_tests/task_p30w_s2r_earlystop/split"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
n=${2:-9}
[[ "$n" =~ ^[1-9]$ ]] || exit 2
case "${1:-verify}" in
    resume) exec "$py" -Bu -m s2r_earlystop.split "$t/三维" "$n" ;;
    verify) ;;
    *) exit 2 ;;
esac
sha256sum --quiet -c "$t/SHA256SUMS"
"$py" -B -m unittest discover -v -s "$t"
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
"$py" -Bu -m s2r_earlystop.split_score "$t/三维" "$tmp/run" "$n"
diff -qr "$t/正式" "$tmp/run"
echo MATCH split
