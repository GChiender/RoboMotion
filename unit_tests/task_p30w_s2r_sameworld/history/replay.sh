#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../../.."
h="$PWD/unit_tests/task_p30w_s2r_sameworld/history"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING=false LANGCHAIN_TRACING_V2=false MUJOCO_GL=egl
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
case "${1:-verify}" in
  test)
    /usr/bin/python3 "${P30W_TEST_RUNNER:-unit_test_line.py}" --root "$h" --task compare --phase "$2" -- "$py" -B -m unittest discover -v -s "${4:-$h}" -p "${3:-test*.py}";;
  measure)
    [[ "$2" = /* && ! -L "$2" && ! -e "$2" ]] || exit 2
    taskset -c 8,10,12,14 "$HOME/miniconda3/envs/isaaclab/bin/python" -Bum s2r_sameworld.history_measure "$2";;
  review)
    [[ "${2:-}" = /* && "${3:-}" = /* && ! -L "$3" && ! -e "$3" ]] || exit 2
    export CUDA_VISIBLE_DEVICES=
    taskset -c 8,10,12,14 "$py" -Bum s2r_sameworld.history_score "$2" "$3"
    taskset -c 8,10,12,14 "$py" -Bum s2r_sameworld.history_phases "$2" "$3"
    taskset -c 8,10,12,14 "$HOME/miniconda3/envs/isaaclab/bin/python" -Bum s2r_sameworld.history_tracks "$2" "$3"
    taskset -c 8,10,12,14 "$py" -Bum s2r_sameworld.history_report "$3";;
  verify)
    [[ ! -e "$h/SHA256SUMS" ]] || sha256sum --quiet -c "$h/SHA256SUMS"
    "$py" -B - "$h" <<'CHECK'
import sys,tempfile,subprocess
from pathlib import Path
h=Path(sys.argv[1])
with tempfile.TemporaryDirectory(dir=h,prefix='.verify-') as temp:
    out=Path(temp)/'review'
    subprocess.run([h/'replay.sh','review',h/'原调度',out],check=True)
    subprocess.run(['diff','-qr',h/'正式',out],check=True)
print('OK, independently regenerated all report files byte for byte')
CHECK
    ;;
  *) exit 2;;
esac
