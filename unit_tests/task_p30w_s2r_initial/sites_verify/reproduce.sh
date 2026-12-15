#!/usr/bin/env bash
set -eu
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
J=unit_tests/task_p30w_s2r_initial/sites_verify
P="${P30W_PROJECT:-$HOME/Workspace/RoboDog}"
Y="${P30W_PYTHON:-$HOME/miniconda3/envs/p30-sim2sim/bin/python}"
V="$P/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/视觉"
dest="${1:?give new folder name}"
[[ "$dest" =~ ^[a-zA-Z0-9_-]+$ && ! -e "$J/$dest" ]]
"$Y" -B -m unittest discover -s "$J" -v
"$Y" -B "$J/verify_sites.py" "$V" "$dest"
"$Y" -B "$J/profiles.py" "$V" "$dest"
"$Y" -B "$J/atlas.py" "$dest"
diff -qr "$J/full" "$J/$dest"
