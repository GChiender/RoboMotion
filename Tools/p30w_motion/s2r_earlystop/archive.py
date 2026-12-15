"""Add only the sealed earlystop delta. Fully offline. No network destinations."""
from pathlib import Path
import sys,tempfile
from unittest.mock import patch
from s2r_frontier.bundle import safe_copy,require,sha,check
from s2r_impact import archive_local as store
from .catalog import ROOT,build
from .context import HERE
from s2r_reentry import archive as parent
from s2r_watch.missions import write
OLD=parent.HERE
GROUPS=("turn","panel","coast","split")

def verify_source(path):
    require(path.is_dir() and path.resolve()==path,'noncanonical source')
    return path

def inspect(f):
    try:store.b.inspect_sim(f)
    except Exception as exc:raise ValueError('rejected '+str(f)) from exc

def collect(o):
    from .grade import GROUPS as STAGES,load
    for name,total in STAGES.items():
        path=HERE/'核验'/(name+'.json')
        note=load(path)
        require(note['group']==name and not note['device'] and note['missions']==total
            and note['receipt']==sha(HERE/name/'回执.json') and note['design']==sha(HERE/name/'设计.json'),'missing record')
    for note in (HERE/'核验').glob('*.json'):
        for file,h in load(note)['files'].items():require(sha(note.parent/file)==h,'output drift')
    a=HERE.parent
    dest=o/ROOT
    verify_source(dest.parent)
    require(not dest.exists() and not dest.is_symlink(),'destination exists')
    for group in GROUPS:
        for entry in (a/group/'SHA256SUMS').read_text().splitlines():
            h,name=entry.split('  ',1)
            require(sha(Path(name))==h,'changed '+name)
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix='.check-earlystop-') as folder:
        temp=Path(folder)/ROOT.name
        for name in ("plan.md","预警撤权.md","面板计划.md","新图计划.md","净空计划.md"):
            if name=='预警撤权.md':
                # Subreports move alongside the main report in this archive.
                temp.mkdir(exist_ok=True)
                with (temp/name).open('x',encoding='utf8') as stream:
                    stream.write((HERE/name).read_text().replace('](../',']('))
            else:
                safe_copy(HERE/name,temp/name)
        for group in (*STAGES,"核验",*GROUPS):
            if group in GROUPS:
                for file in ('plan.md','summary.json'):safe_copy(a/group/file,temp/group/file)
            begin=verify_source(a/group/'正式' if group in GROUPS else HERE/group)
            for file in sorted(begin.rglob('*')):
                require(not file.is_symlink(),'symlink')
                if file.is_file():safe_copy(file,temp/group/('正式' if group in GROUPS else '')/file.relative_to(begin))
        for group in ('coast/三维','split/三维'):
            begin=verify_source(a/group)
            for file in sorted(begin.rglob('*')):
                require(not file.is_symlink() and not file.name.startswith('partial_'),'unexpected')
                if file.is_file():safe_copy(file,temp/group/file.relative_to(begin))
        files=sorted(f for f in temp.rglob('*') if f.is_file())
        require(sum(f.name=="trace.npz" for f in files)==252 and sum(f.suffix==".csv" for f in files)in (26,27),'jobs')
        with (temp/'SHA256SUMS').open('x') as fd:
            for f in files:print(sha(f),f.relative_to(temp),sep='  ',file=fd)
        require(len(check(temp))==len(files),'content changed')
        with patch.object(store,'ROOT',ROOT):
            for f in [*files,temp/'SHA256SUMS']:
                store._key((ROOT/f.relative_to(temp)).as_posix(),sha(f))
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(8) as pool:
                list(pool.map(inspect,[*files,temp/'SHA256SUMS'],chunksize=8))
        require(not dest.exists() and not dest.is_symlink(),'concurrent publication')
        temp.rename(dest)
    print('sealed',len(files)+1,sha(dest/'SHA256SUMS'))

def local(o):
    with patch.object(store,'ROOT',ROOT):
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
