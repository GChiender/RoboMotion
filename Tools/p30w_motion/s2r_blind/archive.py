"""Add only the sealed blind-approach delta. Fully offline. No network destinations."""
from pathlib import Path
import json,sys,tempfile
from unittest.mock import patch
from s2r_frontier.bundle import safe_copy,require,sha,check
from s2r_impact import archive_local as store,archive_check as previous
from .catalog import ROOT,build
from .runs import HERE,write,e
OLD=HERE.parents[1]/'task_p30w_s2r_impact/main'

def verify_source(path):
    require(path.is_dir() and path.resolve()==path,'noncanonical source')
    return path

def collect(o):
    a=HERE.parent
    dest=o/ROOT
    verify_source(dest.parent)
    require(not dest.exists() and not dest.is_symlink(),'destination exists')
    for group in ('rear','clock','cold'):
        for entry in (a/group/'SHA256SUMS').read_text().splitlines():
            h,name=entry.split('  ',1)
            require(sha(Path(name))==h,'changed '+name)
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix='.check-blind-') as folder:
        temp=Path(folder)/ROOT.name
        for name in ('plan.md','候位计划.md','实录计划.md','盲口对照.md','抽查.json','复核.csv'):
            safe_copy(HERE/name,temp/name)
        for group in ('巡检','候位','新时刻','实录','核验','rear','clock','cold'):
            begin=verify_source(a/group/'正式' if group in ('rear','clock','cold') else HERE/group)
            for file in sorted(begin.rglob('*')):
                require(not file.is_symlink(),'symlink')
                if file.is_file():safe_copy(file,temp/group/file.relative_to(begin))
        files=sorted(f for f in temp.rglob('*') if f.is_file())
        require(sum(f.name=='trace.npz' for f in files)==288 and sum(f.name.endswith('-run.json') for f in files)==288,'jobs')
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
    from . import board
    f=out/'盲口观察.html'
    with f.open('x',encoding='utf-8') as stream:stream.write(board.render(o/ROOT))
    return sha(f)

def local(o):
    with patch.object(store,'ROOT',ROOT):
        v=store.freeze(o/'备份',sha(o/ROOT/'SHA256SUMS'))
    write(HERE/'锚点.json',v)
    print(v)

def rebuild(o):
    anchor=e.receipts.read(HERE/'锚点.json')
    prior=e.receipts.read(OLD/'锚点.json')
    backup=o/'备份'
    with tempfile.TemporaryDirectory() as folder:
        out=Path(folder)
        with patch.object(store,'ROOT',ROOT):
            inputs=store._open(backup,out,anchor)
        old=store.recover(backup,out,prior)
        stage=out/'impact'
        stage.mkdir()
        data=previous.catalog.build(out,out/'reserve.sqlite3',stage)
        require(data['files']==old['restored_paths']==42553 and data['sqlite_sha256']==previous.SQLITE,'previous index')
        chart=previous.clearance.render(out/store.ROOT)
        html=stage/'预警提前量.html'
        with html.open('x') as stream:stream.write(chart)
        require(sha(html)=='b9e6938aa61ae468c3046353b845b196273c1228a17d60a08b7710b272a312aa','prior page')
        with patch.object(store,'ROOT',ROOT):
            note=store._copy(*inputs)
        current=build(out,stage/'巡检.sqlite3',out,note['manifest_sha256'])
        require(current['files']==42553+note['new_paths'] and current['sqlite_sha256']==sha(HERE/'巡检.sqlite3'),'index')
        h=page(out,out)
        require(h==sha(HERE/'盲口观察.html'),'HTML')
        note.update(current,restored_paths=current['files'],restored_trees=20,rebuilt_pages=10,html_sha256=h,
                  previous_versions=[*old['previous_versions'],old['version']],previous_sqlite_sha256=previous.SQLITE)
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
