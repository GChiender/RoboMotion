"""Add only the sealed coast delta. Fully offline. No network destinations."""
from pathlib import Path
import sys,tempfile
from unittest.mock import patch
from s2r_frontier.bundle import safe_copy,require,sha,check
from s2r_impact import archive_local as store
from .catalog import ROOT,build
from .study import HERE
from s2r_sweep import archive as parent
from s2r_watch.missions import write
OLD=parent.HERE
GROUPS=('load','fresh','lead')

def verify_source(path):
    require(path.is_dir() and path.resolve()==path,'noncanonical source')
    return path

def inspect(f):
    try:store.b.inspect_sim(f)
    except Exception as exc:raise ValueError('rejected '+str(f)) from exc

def collect(o):
    a=HERE.parent
    dest=o/ROOT
    verify_source(dest.parent)
    require(not dest.exists() and not dest.is_symlink(),'destination exists')
    for group in GROUPS:
        for entry in (a/group/'SHA256SUMS').read_text().splitlines():
            h,name=entry.split('  ',1)
            require(sha(Path(name))==h,'changed '+name)
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix='.check-coast-') as folder:
        temp=Path(folder)/ROOT.name
        for name in ('plan.md','余转与预警.md','排程.md','来源.json','留图.md','提前计划.md'):
            if name=='余转与预警.md':
                # Subreports move alongside the main report in this archive.
                temp.mkdir(exist_ok=True)
                with (temp/name).open('x',encoding='utf8') as stream:
                    stream.write((HERE/name).read_text().replace('](../',']('))
            else:
                safe_copy(HERE/name,temp/name)
        raw=verify_source(a/'lead/实录')
        for file in sorted(raw.rglob('*')):
            require(not file.is_symlink(),'symlink')
            if file.is_file():safe_copy(file,temp/'lead/实录'/file.relative_to(raw))
        for group in ('地图','回放','新图','提前','核验','早核','逐拍','预测','筛查','汇总',*GROUPS):
            if group in GROUPS:
                safe_copy(a/group/'plan.md',temp/group/'plan.md')
            begin=verify_source(a/group/'正式' if group in GROUPS else HERE/group)
            for file in sorted(begin.rglob('*')):
                require(not file.is_symlink(),'symlink')
                if file.is_file():safe_copy(file,temp/group/('正式' if group in GROUPS else '')/file.relative_to(begin))
        files=sorted(f for f in temp.rglob('*') if f.is_file())
        require(sum(f.name=='trace.npz' for f in files)==298 and sum(f.name.endswith('-run.json') for f in files)==298,'jobs')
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
