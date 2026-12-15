#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
t=unit_tests/task_p30w_s2r_frontier/eye
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py="$HOME/miniconda3/envs/isaaclab/bin/python"
ref="$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉/过渡恢复01"
(cd "$ref"; sha256sum --quiet -c SHA256SUMS)
"$py" -B "$t/verify.py" "$ref"
if [[ ${1:-verify} == replay ]]; then
   tmp=$(mktemp -d "$t/replay.XXXXXXXX")
   echo "$tmp"
   "$py" -B -m s2r_frontier.eye_run "$tmp/output"
   "$py" -B "$t/verify.py" "$tmp/output"
   (cd "$tmp/output";find . -type f -print0|LC_ALL=C sort -z|xargs -0 sha256sum)> "$tmp/out.sha256"
   (cd "$ref";sha256sum --quiet -c "$OLDPWD/$tmp/out.sha256")
   echo MATCH
fi
