#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
a="$PWD/unit_tests/task_p30w_s2r_unseen/optic"
gpu="$HOME/miniconda3/envs/isaaclab/bin/python"
py="$HOME/miniconda3/envs/p30-sim2sim/bin/python"
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OPENCV_OPENCL_RUNTIME=disabled
export TRANSFORMERS_OFFLINE=1 LANGSMITH_TRACING=false LANGCHAIN_TRACING=false
[[ "${1:-verify}" == verify ]] || exit 2
sha256sum --quiet -c "$a/SHA256SUMS"
"$gpu" -B -m unittest discover -v -s "$a"
temp=$(mktemp -d "$a/.verify.XXXXXXXX")
trap 'rm -r -- "$temp"' EXIT
"$py" -B -m s2r_unseen.optic_sim "$temp/姿态.npz"
"$gpu" -B -m s2r_unseen.optic_run "$temp/正式" "$temp/姿态.npz"
diff -qr -x '报告.md' "$a/正式" "$temp/正式"
sha256sum --quiet -c "$a/SHA256SUMS"
echo 'MATCH optic SR9/full gyro, C184 D12'
