"""Add only the sealed refuge delta. Fully offline. No network destinations."""
from pathlib import Path
import json,sys,tempfile
from unittest.mock import patch
from s2r_frontier.bundle import safe_copy,require,sha,check
from s2r_impact import archive_local as store,archive_check as previous
from .catalog import ROOT,build
from .study import HERE
from s2r_detour.experiment import e
from s2r_sentinel import archive as parent
from s2r_watch.missions import write
from contextlib import nullcontext
from types import SimpleNamespace
OLD=parent.HERE
GROUPS=('layout','optic','wheel','fault')

def verify_source(path):
    require(path.is_dir() and path.resolve()==path,'noncanonical source')
    return path

def collect(o):
    a=HERE.parent
    dest=o/ROOT
    verify_source(dest.parent)
    require(not dest.exists() and not dest.is_symlink(),'destination exists')
    for group in GROUPS:
        for entry in (a/group/'SHA256SUMS').read_text().splitlines():
            h,name=entry.split('  ',1)
            require(sha(Path(name))==h,'changed '+name)
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix='.check-refuge-') as folder:
        temp=Path(folder)/ROOT.name
        for name in ('plan.md','通道避让与失联.md','补充计划.md','遮挡复核.md','抽查.json'):
            if name=='通道避让与失联.md':
                # Subreports move alongside the main report in this archive.
                temp.mkdir(exist_ok=True)
                with (temp/name).open('x',encoding='utf8') as stream:
                    stream.write((HERE/name).read_text().replace('](../',']('))
            else:
                safe_copy(HERE/name,temp/name)
        for group in ('巡检','旧图','核验',*GROUPS):
            if group in GROUPS:
                safe_copy(a/group/'plan.md',temp/group/'plan.md')
            if group=='layout':safe_copy(a/group/'初检拒绝.json',temp/group/'初检拒绝.json')
            begin=verify_source(a/group/'正式' if group in GROUPS else HERE/group)
            for file in sorted(begin.rglob('*')):
                require(not file.is_symlink(),'symlink')
                if file.is_file():safe_copy(file,temp/group/('正式' if group in GROUPS else '')/file.relative_to(begin))
        files=sorted(f for f in temp.rglob('*') if f.is_file())
        require(sum(f.name=='trace.npz' for f in files)==183 and sum(f.name.endswith('-run.json') for f in files)==183,'jobs')
        with (temp/'SHA256SUMS').open('x') as fd:
            for f in files:print(sha(f),f.relative_to(temp),sep='  ',file=fd)
        require(len(check(temp))==len(files),'content changed')
        with patch.object(store,'ROOT',ROOT):
            for f in [*files,temp/'SHA256SUMS']:
                store._key((ROOT/f.relative_to(temp)).as_posix(),sha(f))
                try:store.b.inspect_sim(f)
                except Exception as exc:raise ValueError('rejected '+str(f.relative_to(temp))) from exc
        require(not dest.exists() and not dest.is_symlink(),'concurrent publication')
        temp.rename(dest)
    print('sealed',len(files)+1,sha(dest/'SHA256SUMS'))

def page(o,out):
    from . import view
    f=out/'人行通道复盘.html'
    with f.open('x',encoding='utf-8') as stream:stream.write(view.render(o/ROOT))
    return sha(f)

def local(o):
    with patch.object(store,'ROOT',ROOT):
        v=store.freeze(o/'备份',sha(o/ROOT/'SHA256SUMS'))
    write(HERE/'锚点.json',v)
    print(v)

def rebuild(o):
    anchor=e.receipts.read(HERE/'锚点.json')
    with tempfile.TemporaryDirectory() as folder:
        out=Path(folder)
        with patch.object(store,'ROOT',ROOT):
            inputs=store._open(o/'备份',out,anchor)
        # Keep the parent recovery directory alive until the new index has been rebuilt.
        # Only its scoped owner changes, no patched content or verification functions.
        owner=SimpleNamespace(TemporaryDirectory=lambda:nullcontext(folder))
        with patch.object(parent,'tempfile',owner):
            prev=parent.rebuild(o)
        require(prev['files']==61979 and prev['sqlite_sha256']==sha(out/'巡检.sqlite3')==
                sha(OLD/'巡检.sqlite3') and prev['html_sha256']==sha(OLD/'巡检提前量.html'),'parent')
        with patch.object(store,'ROOT',ROOT):
            note=store._copy(*inputs)
        result=out/'refuge'
        result.mkdir()
        current=build(out,out/'巡检.sqlite3',result,note['manifest_sha256'])
        require(current['files']==prev['files']+note['new_paths'] and current['sqlite_sha256']==sha(HERE/'巡检.sqlite3'),'index')
        h=page(out,result)
        require(h==sha(HERE/'人行通道复盘.html'),'HTML')
        note.update(current,restored_paths=current['files'],restored_trees=prev['restored_trees']+1,
            rebuilt_pages=prev['rebuilt_pages']+1,html_sha256=h,
            previous_versions=[*prev['previous_versions'],prev['version']],previous_sqlite_sha256=prev['sqlite_sha256'])
        return note

if __name__=='__main__':
    mode=sys.argv[1];o=Path(sys.argv[2])
    if mode=='seal':collect(o)
    elif mode=='freeze':local(o)
    elif mode=='index':
        print(build(o,OLD/'巡检.sqlite3',HERE,sha(o/ROOT/'SHA256SUMS')))
    elif mode=='page':print(page(o,HERE))
    elif mode=='restore':
        note=rebuild(o)
        if len(sys.argv)>3:write(Path(sys.argv[3]),note)
        print(json.dumps(note,ensure_ascii=False))
    else:raise ValueError('invalid action')
