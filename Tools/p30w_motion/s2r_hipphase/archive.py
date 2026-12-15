"""Add only the sealed synthetic rooms and offline calibration. Fully offline. No network destinations."""
from pathlib import Path
import sys,tempfile,re
from unittest.mock import patch
from s2r_frontier.bundle import safe_copy,require,sha,check
from s2r_impact import archive_local as store
from .catalog import ROOT,build
from .source import HERE,PIN,OLD

from s2r_watch.missions import write

GROUPS=("gait","plant","frame","guard")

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
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix='.check-hipphase-') as folder:
        temp=Path(folder)/ROOT.name
        import json
        for name in ("plan.md","试验.md","复演/方案.json","巡检/计划.json","新场/计划.json"):
            safe_copy(HERE/name,temp/name)
        for group in GROUPS:
            source=verify_source(a/group/'正式')
            for f in source.iterdir():
                require(f.suffix in ('.json','.md','.csv') and f.is_file(),'unexpected file')
                safe_copy(f,temp/group/'正式'/f.name)
        from .source import read
        for folder in ('分析','评估','新场评估'):
            for f in verify_source(HERE/folder).iterdir():
                require(f.suffix=='.csv' or f.name=='地图.json','unsupported file')
                safe_copy(f,temp/folder/f.name)
        from . import patrol,transfer
        trials=read(HERE/'分析/时钟.csv')
        require(len(trials)==180,'rollouts')
        for r in trials:
            require(r['arm'] in transfer.ARMS and re.fullmatch('[一-龥]+_[0-9]{3}|D1',r['record']),'record')
            p=Path('复演')/r['record']/(r['arm']+'.npz')
            require(sha(HERE/p)==r['file'],'trajectory')
            safe_copy(HERE/p,temp/p)
        for r in read(HERE/'评估/工单.csv')+read(HERE/'新场评估/工单.csv'):
            require(patrol.MODES.get(r['arm'])==r['mode']
                and re.fullmatch('[A-Z][0-9]{2,3}',r['site']),'job')
            p=Path('新场' if r['site'].startswith('H') else '巡检')/r['arm']/(r['site']+'_'+r['mode'])
            for name,col in [('log.json','events'),('trace.npz','trace'),('sign.npz','sign_sha'),('receipts.json','delivery_sha')]:
                if not r[col] and name=='sign.npz':
                    require(not (HERE/p/name).exists(),'missing log')
                    continue
                require(sha(HERE/p/name)==r[col],'job digest')
                safe_copy(HERE/p/name,temp/p/name)
        files=sorted(f for f in temp.rglob('*') if f.is_file())
        require(sum(f.name=='trace.npz' for f in files)==272,'coverage')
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
