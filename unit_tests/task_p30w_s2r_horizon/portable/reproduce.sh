#!/usr/bin/env bash
# Offline local simulation. Only a small subset of the immutable data store is copied.
set -euo pipefail
cd "$(dirname "$0")"
test ! -e "$1"
report=$(realpath -- "$1")
py=$HOME/miniconda3/envs/p30-sim2sim/bin/python
store=$HOME/Workspace/RoboDog/实验/P30W_仿真训练/手动双向三圈_20261212T100859Z/备份
src=$(realpath ../../../Tools/p30w_motion/s2r_horizon/portable.py)
"$py" -I -B - "$src" "$store" "$report" <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
import importlib.util,shutil,subprocess,sys
src,backup,report=map(Path,sys.argv[1:])
spec=importlib.util.spec_from_file_location('portable',src)
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
kit=Path.cwd()/'frozen'
rows=m.pinned(kit,Path('inputs.json'),m.INPUTS)['rows']
sim,primary=m.indexes(backup)
objects={Path('.仿真对象')/Path(sim[Path(r['path']).relative_to(m.SCENE).as_posix()]['destination']).name for r in rows if r['kind']=='simulation'}
files=objects|{Path('仿真增量')/m.VERSION/'仿真索引.json',Path('待传清单.json'),Path('全场母源.npz')}
files|={Path('PostgreSQL')/name for name in ('schema.json','restore.json',*(k+'.copy.txt.gz' for k in m.POST))}
with TemporaryDirectory() as temp:
    home=Path(temp)
    trimmed=home/'subset'
    for rel in sorted(files):
        path=backup/rel
        assert path.resolve()==path and path.is_file()
        (trimmed/rel).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,trimmed/rel)
    shutil.copyfile(src,home/src.name)
    dest=home/'frozen'
    dest.mkdir()
    for name in ('inputs.json','supplement.tar'):shutil.copyfile(kit/name,dest/name)
    print('subset',len(files),'paths',len(objects),'simulation objects',sum((trimmed/f).stat().st_size for f in files),'bytes',flush=True)
    # No PYTHONPATH or user site. The actual model runs in a fresh unprivileged mount namespace.
    subprocess.run([sys.executable,'-B','-I',str(home/src.name),str(trimmed),str(dest),str(report)],cwd=home,env={'PATH':'/usr/bin:/bin','LC_ALL':'C.UTF-8'},check=True,timeout=480)
PY
