#!/usr/bin/env bash
# Offline, complete from encoded packets through frozen replay in a fresh output directory.
set -euo pipefail
if (( $# != 1 )); then
    echo '用法：复跑.sh 新的输出目录' >&2
    exit 2
fi
scripts=$(cd -- "$(dirname -- "$0")" && pwd)
project=$(cd -- "$scripts/../../.." && pwd)
root=$(realpath -m -- "$1")
mkdir -- "$root"
motion="$project/Tools/p30w_motion/motion"
export PYTHONDONTWRITEBYTECODE=1
/usr/bin/python3 -B "$scripts/generate.py" "$root/fixtures"
/usr/bin/python3 -B "$scripts/verify_raw.py" --fixtures "$root/fixtures" --out "$root/原始报文核验.json"
"$motion" calibrate --train "$root/fixtures/synthetic_train" --validate "$root/fixtures/synthetic_holdout" --out "$root/验证"
"$motion" validate --profile "$root/验证/profile.json" --session "$root/fixtures/synthetic_holdout" --out "$root/冻结复算"
for file in profile.json report.json per_joint.csv releases.csv; do
    cmp "$root/验证/$file" "$root/冻结复算/$file"
done
P30W_CHECK_DIR="$root" /usr/bin/python3 -B "$scripts/test_coverage.py"
REPORT16_ROOT="$root" REPORT16_RUN="$root/验证" /usr/bin/python3 -B "$scripts/test_report16.py"
/usr/bin/python3 -B "$scripts/report16.py" "$root"
/usr/bin/python3 -B "$scripts/plot_delays.py" "$root"
