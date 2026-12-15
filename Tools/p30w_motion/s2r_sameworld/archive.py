"""Add only the sealed synthetic rooms and offline calibration. Fully offline. No network destinations."""
from pathlib import Path
import sys,tempfile,re
from unittest.mock import patch
from s2r_frontier.bundle import safe_copy,require,sha,check
from s2r_impact import archive_local as store
from .catalog import ROOT,build
from .run import HERE,PIN,PARENT as OLD

from s2r_watch.missions import write

GROUPS=("history","dynamics","pixels")

def verify_source(path):
    require(path.is_dir() and path.resolve()==path,'noncanonical source')
    return path

def inspect(f):
    try:store.b.inspect_sim(f)
    except Exception as exc:raise ValueError('rejected '+str(f)) from exc

def collect(o):
    require(sha(OLD.parent/"SHA256SUMS")==PIN,"parent changed")
    a=HERE.parent
    dest=o/ROOT
    verify_source(dest.parent)
    require(not dest.exists() and not dest.is_symlink(),'destination exists')
    for group in GROUPS:
        for entry in (a/group/'SHA256SUMS').read_text().splitlines():
            h,name=entry.split('  ',1)
            require(sha(Path(name))==h,'changed '+name)
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix='.check-tour-') as folder:
        temp=Path(folder)/ROOT.name
        import json,gzip,shutil
        for name in ('plan.md','limits.md','排班.md','排班依据.json','对照摘要.json'):
            safe_copy(HERE/name,temp/name)
        with (temp/'巡检对照.md').open('x') as fd:
            fd.write((HERE/'巡检对照.md').read_text().replace('](../','](').replace('[交互结果](同图接续.html)','交互结果由本地恢复程序重建'))
        physics=0
        for sub in ('物理','连续','自动','评估','旧版',*GROUPS):
            if sub in GROUPS:
                source=a/sub/'正式'
                prefix=temp/sub/'正式'
                for n in ['plan.md','summary.json','frozen.json','复验.md','identity.md']:
                    if (a/sub/n).exists():safe_copy(a/sub/n,temp/sub/n)
            else:
                source=HERE/sub
                prefix=temp/sub
            if sub in ('物理','连续','自动'):
                trials=list(source.rglob('rounds.json'))
                require(len(trials)==(1 if sub=='自动' else 36),'missing trials')
                for file in trials:
                    receipt=json.loads(file.read_text())
                    require(receipt['offline'] and not receipt['hardware'],'device')
                physics+=len(trials)
            for f in sorted(verify_source(source).rglob('*')):
                require(not f.is_symlink(),'alias')
                rel=f.relative_to(source)
                if not f.is_file() or '日志' in rel.parts or f.name in ('selection.tmp','配置.json'):continue
                safe_copy(f,prefix/rel)
        raw=verify_source(a/'history/原调度')
        for n in ('环境.json','整场.csv','资源.csv'):
            safe_copy(raw/n,temp/'history/原调度'/n)
        packed=raw/'内部.jsonl.gz'
        require(not packed.is_symlink(),'redirect')
        with gzip.open(packed,'rb') as src,(temp/'history/原调度/内部.jsonl').open('xb') as destfile:
            shutil.copyfileobj(src,destfile)
        files=sorted(f for f in temp.rglob('*') if f.is_file())
        require(sum(f.name=='trace.npz' for f in files)==physics and sum(f.name.endswith('-rgb.npz') for f in files)==physics,'physics')
        with (temp/'SHA256SUMS').open('x') as fd:
            for f in files:print(sha(f),f.relative_to(temp),sep='  ',file=fd)
        require(len(check(temp))==len(files),'content changed')
        with patch.object(store,'ROOT',ROOT):
            for f in [*files,temp/'SHA256SUMS']:
                store._key((ROOT/f.relative_to(temp)).as_posix(),sha(f))
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(12) as pool:
                list(pool.map(inspect,[*files,temp/'SHA256SUMS'],chunksize=8))
        require(not dest.exists() and not dest.is_symlink(),'concurrent publication')
        temp.rename(dest)
    print('sealed',len(files)+1,sha(dest/'SHA256SUMS'))

def inspected(entry):
    f,base,h=entry
    rel=f.relative_to(base).as_posix()
    name=store._key(rel,h)
    inspect(f)
    require(sha(f)==h,'changed during inspection')
    return dict(source=rel,destination=name,sha256=h,bytes=f.stat().st_size)

def sources(backup,digest):
    # Preserve the parent's canonical order, path rules and full per-file scans.
    from concurrent.futures import ProcessPoolExecutor
    root=store._directory(backup.parent/ROOT)
    store.b.ar.guard(root,backup)
    files=store._inventory(root,digest)
    with ProcessPoolExecutor(12) as pool:
        rows=list(pool.map(inspected,[(f,backup.parent,h) for f,h in files.items()],chunksize=5))
    return dict(run_id=store.b.RUN,capture_id=store.b.CAP,files=rows)

def local(o):
    with patch.object(store,'ROOT',ROOT), patch.object(store,'_sources',sources):
        v=store.freeze(o/'备份',sha(o/ROOT/'SHA256SUMS'))
    write(HERE/'锚点.json',v)
    print(v)

if __name__=='__main__':
    mode=sys.argv[1];o=Path(sys.argv[2])
    if mode=='seal':collect(o)
    elif mode=='freeze':local(o)
    elif mode=='index':
        print(build(o,OLD/'巡检.sqlite3',HERE,sha(o/ROOT/'SHA256SUMS')))
    else:raise ValueError('invalid action')
