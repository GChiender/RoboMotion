#!/usr/bin/env bash
# Fresh bootstrap only. All bootstrap checks and outputs remain local.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
src=Tools/p30w_motion/s2r_margin
testdir=$PWD/unit_tests/task_p30w_s2r_margin/rebuild
backup=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/备份
case "${1:-verify}" in
verify)
    "$py" -IB - "$testdir" "$src" "$backup" <<'PY'
import sys,subprocess,shutil,tempfile,filecmp
from pathlib import Path
d,src,backup=map(Path,sys.argv[1:])
with tempfile.TemporaryDirectory(dir=d) as td:
    root=Path(td)
    for name in ('rebuild.py','rebuild_cut.py','rebuild_lib.py'):
        shutil.copyfile(src/name,root/name)
    shutil.copytree(d/'frozen',root/'frozen')
    args=[sys.executable,'-IB','rebuild.py',str(backup),'frozen','out']
    subprocess.run(args,cwd=root,check=True)
    files=sorted(p.name for p in (root/'out').iterdir())
    # Only compare with local validation artifacts after the blind runner exits.
    if (len(files)!=9 or files!=sorted(p.name for p in (d/'blind').iterdir())
            or not all(filecmp.cmp(root/'out'/k,d/'blind'/k,shallow=False) for k in files)):
        raise ValueError('reconstruction')
    print('byte-identical',files)
PY
    ;;
link)
    clip=$HOME/Workspace/RoboDog/实验/P30W_动作整理/手动双向三圈_20261212T100859Z/主操作段_原频率.npz
    "$py" -IB "$src/rebuild_link.py" "$backup" "$testdir/frozen" "$clip"|cmp - "$testdir/link.json"
    echo "same primary clip evidence"
    ;;
freeze-check)
    "$py" -IB - "$testdir" "$src" <<'PY'
import sys,subprocess,tempfile,filecmp
from pathlib import Path
d,src=map(Path,sys.argv[1:])
prior=d.parents[1]/'task_p30w_s2r_contactfit/vault/frozen'
with tempfile.TemporaryDirectory(dir=d) as td:
    out=Path(td)/'regenerated'
    subprocess.run([sys.executable,'-IB',str(src/'rebuild_freeze.py'),str(prior),str(out)],check=True)
    for k in ('inputs.json','portable.py','supplement.tar'):
        if not filecmp.cmp(d/'frozen'/k,out/k,shallow=False):raise ValueError(k)
    print('same local supplement')
PY
    ;;
*) echo 'Usage: reproduce.sh [verify|freeze-check|link]' >&2; exit 2;;
esac
