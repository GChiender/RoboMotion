"""Add only the sealed synthetic rooms and offline calibration. Fully offline. No network destinations."""
from pathlib import Path
import sys,tempfile,re
from unittest.mock import patch
from s2r_frontier.bundle import safe_copy,require,sha,check
from s2r_impact import archive_local as store
from .catalog import ROOT,build
from .source import HERE,PIN,OLD

from s2r_watch.missions import write

GROUPS=("phase","geometry","vision")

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
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix='.check-contactbias-') as folder:
        temp=Path(folder)/ROOT.name
        import json
        for name in ("plan.md","缩放.md","测距.md","低障.md","停车/计划.json"):
            safe_copy(HERE/name,temp/name)
        for group in GROUPS:
            source=verify_source(a/group/'正式')
            for f in source.iterdir():
                require(f.suffix in ('.json','.md','.csv') and f.is_file(),'unexpected file')
                safe_copy(f,temp/group/'正式'/f.name)
        from .source import read
        for folder in ('物理','缩放','对照','复核'):
            for f in verify_source(HERE/folder).iterdir():
                require(f.suffix=='.csv' or f.name in ('方案.json','轮时序.json'),'unsupported file')
                safe_copy(f,temp/folder/f.name)
        from . import patrol
        for r in read(HERE/'复核/工单.csv'):
            require(r['case'] in patrol.CASES and re.fullmatch('[A-Z][0-9]{2,3}',r['site']),'job')
            p=Path('停车')/r['case']/'normal'/(r['site']+'_stable')
            for name,col in [('log.json','log'),('trace.npz','trace'),('sign.npz','rgb'),('receipts.json','receipt')]:
                require(sha(HERE/p/name)==r[col],'job digest')
                safe_copy(HERE/p/name,temp/p/name)
        for group in ('测距','低障'):
            for name in ['方案.json','工况.csv','制动.csv']:
                safe_copy(HERE/group/name,temp/group/name)
            for r in read(HERE/group/'工况.csv'):
                require(r['case'] in ('range','clear') and re.fullmatch('[A-Z][0-9]{2,3}',r['site']),'case')
                p=Path(group)/r['case']/'normal'/(r['site']+'_stable')
                for name,col in [('log.json','log'),('trace.npz','trace'),('sign.npz','rgb'),('receipts.json','receipt')]:
                    require(sha(HERE/p/name)==r[col],'scan digest')
                    safe_copy(HERE/p/name,temp/p/name)
                if r['case']=='clear':
                    from .audit import BASE
                    for name in ['station1.png','station2.png','station3.png']:
                        require(sha(HERE/p/name)==sha(BASE/'巡检/normal'/p.name/name),'camera')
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
