"""Add only the sealed synthetic rooms and offline calibration. Fully offline. No network destinations."""
from pathlib import Path
import sys,tempfile,re
from unittest.mock import patch
from s2r_frontier.bundle import safe_copy,require,sha,check
from s2r_impact import archive_local as store
from .catalog import ROOT,build
from .source import HERE,PIN,OLD

from s2r_watch.missions import write

GROUPS=("long","phase","redundant")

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
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix='.check-firstdiv-') as folder:
        temp=Path(folder)/ROOT.name
        import json
        for name in ("plan.md","共时.md","记忆.md","闭环.md","双毫秒.md","二拍.md","跨段.md"):
            safe_copy(HERE/name,temp/name)
        for group in GROUPS:
            source=verify_source(a/group/'正式')
            for f in source.iterdir():
                require(f.suffix in ('.json','.md','.csv') and f.is_file(),'unexpected file')
                safe_copy(f,temp/group/'正式'/f.name)
        for folder in ('观测','共时','记忆','闭环','二拍','跨段','余量'):
            for f in verify_source(HERE/folder).iterdir():
                require(f.suffix in ('.csv','.json'),'file type')
                safe_copy(f,temp/folder/f.name)
        root=verify_source(a/'redundant/实跑')
        for file in root.rglob('*'):
            require(not file.is_symlink(),'link in source')
            if file.is_dir():continue
            require(file.suffix in ('.csv','.json','.png','.npz'),'patrol file')
            safe_copy(file,temp/'实跑'/file.relative_to(root))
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
