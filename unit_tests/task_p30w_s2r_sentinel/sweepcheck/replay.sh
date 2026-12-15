#!/usr/bin/env bash
set -euo pipefail
t=$(cd "$(dirname "$0")" && pwd)
cd "$t/../../.."
export PYTHONPATH="$PWD/Tools/p30w_motion:$PWD/Tools:$PWD/unit_tests/task_p30w_patrol30/core"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
sha256sum --quiet -c "$t/SHA256SUMS"
"$py" -B -m unittest discover -s "$t" -v
"$py" -B -m unittest -v test_mission.Check.test_lights test_mission.Check.test_none test_mission.Check.test_all
"$py" -B - "$t" <<'PY'
import sys,tempfile
from pathlib import Path
from s2r_sentinel.ledger import audit,sha,require
t=Path(sys.argv[1])
with tempfile.TemporaryDirectory(dir=t) as folder:
    audit(t.parent/'main/整批',Path(folder))
    for name in ['明细.csv','汇总.json']:
        require(sha(t/'核验'/name)==sha(Path(folder)/name),name)
PY
