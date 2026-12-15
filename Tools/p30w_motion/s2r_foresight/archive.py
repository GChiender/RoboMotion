"""Add only the sealed synthetic rooms and offline calibration. Fully offline. No network destinations."""
from pathlib import Path
import sys,tempfile,re
from unittest.mock import patch
from s2r_frontier.bundle import safe_copy,require,sha,check
from s2r_impact import archive_local as store
from .catalog import ROOT,build
from .rooms import HERE
from s2r_unseen import archive as parent
from s2r_watch.missions import write
OLD=parent.HERE
GROUPS=("phase","contact","panel","localize","arrival")

def verify_source(path):
    require(path.is_dir() and path.resolve()==path,'noncanonical source')
    return path

def inspect(f):
    try:store.b.inspect_sim(f)
    except Exception as exc:raise ValueError('rejected '+str(f)) from exc

def collect(o):
    from .agent import rows,MAIN,ALT,GROUPS as scenarios,bank
    from .rooms import load
    from .approach import EXTRA
    for base in (MAIN,ALT):
        for name in scenarios:rows(base,name)
    report=load(EXTRA/'核验/单穿.json')
    for f,digest in report['files'].items():require(sha(EXTRA/'核验'/f)==digest,'supplement')
    require(sha(EXTRA/'单穿/回执.json')==report['receipt'] and sha(EXTRA/'单穿/设计.json')==report['design'],'probe')
    require(sha(OLD.parent/'SHA256SUMS')==bank()['versions']['SHA256SUMS'],'parent changed')
    a=HERE.parent
    dest=o/ROOT
    verify_source(dest.parent)
    require(not dest.exists() and not dest.is_symlink(),'destination exists')
    for group in GROUPS:
        for entry in (a/group/'SHA256SUMS').read_text().splitlines():
            h,name=entry.split('  ',1)
            require(sha(Path(name))==h,'changed '+name)
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix='.check-foresight-') as folder:
        temp=Path(folder)/ROOT.name
        for name in ("plan.md","加测计划.md","到点补测.md","巡检预判.md","调度.json","压力地图.json","全部地图.json","后向时刻.json","跳闸.json","无接点.json","净空.json","完成.json"):
            if name=='巡检预判.md':
                # Subreports move alongside the main report in this archive.
                temp.mkdir(exist_ok=True)
                with (temp/name).open('x',encoding='utf8') as stream:
                    stream.write((HERE/name).read_text().replace('](../',']('))
            else:
                safe_copy(HERE/name,temp/name)
        for group in ("原路","预判","补测","判读",*GROUPS):
            if group in GROUPS:
                safe_copy(a/group/'plan.md',temp/group/'plan.md')
                if group=='localize':safe_copy(a/group/'精化计划.md',temp/group/'精化计划.md')
            begin=verify_source(a/group/'正式' if group in GROUPS else HERE/group)
            for file in sorted(begin.rglob('*')):
                require(not file.is_symlink(),'symlink')
                if not file.is_file():continue
                out=temp/group/('正式' if group in GROUPS else '')/file.relative_to(begin)
                if file.suffix=='.md' and group in GROUPS:
                    def link(m):
                        resolved=(file.parent/m[1]).resolve(strict=True)
                        require(resolved.is_relative_to(HERE.parents[2]),'link out of tree')
                        return ']('+str(resolved)+')'
                    out.parent.mkdir(exist_ok=True,parents=True)
                    with out.open('x',encoding='utf8') as fd:
                        fd.write(re.sub(r'\]\((\.\./[^)]+)\)',link,file.read_text()))
                else:safe_copy(file,out)
        files=sorted(f for f in temp.rglob('*') if f.is_file())
        require(sum(f.name=="trace.npz" for f in files)==140 and sum(f.name.endswith("-rgb.npz") for f in files)==140,'jobs')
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
