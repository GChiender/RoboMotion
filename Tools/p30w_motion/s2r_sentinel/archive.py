"""Add only the sealed sentinel delta. Fully offline. No network destinations."""
from pathlib import Path
import json,sys,tempfile
from unittest.mock import patch
from s2r_frontier.bundle import safe_copy,require,sha,check
from s2r_impact import archive_local as store,archive_check as previous
from .catalog import ROOT,build
from .study import HERE
from s2r_detour.experiment import e
from s2r_detour import archive as detour
from s2r_vantage import archive as vantage
from s2r_watch.missions import write
from s2r_watch import archive as watch
from s2r_blind import archive as blind
OLD=HERE.parents[1]/'task_p30w_s2r_vantage/main'

def verify_source(path):
    require(path.is_dir() and path.resolve()==path,'noncanonical source')
    return path

def collect(o):
    a=HERE.parent
    dest=o/ROOT
    verify_source(dest.parent)
    require(not dest.exists() and not dest.is_symlink(),'destination exists')
    for group in ('phase','sight','camera'):
        for entry in (a/group/'SHA256SUMS').read_text().splitlines():
            h,name=entry.split('  ',1)
            require(sha(Path(name))==h,'changed '+name)
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix='.check-sentinel-') as folder:
        temp=Path(folder)/ROOT.name
        for name in ('plan.md','提前量与巡检.md','抽查.json'):
            safe_copy(HERE/name,temp/name)
        for group in ('巡检','核验','phase','sight','camera'):
            begin=verify_source(a/group/'正式' if group in ('phase','sight','camera') else HERE/group)
            for file in sorted(begin.rglob('*')):
                require(not file.is_symlink(),'symlink')
                if file.is_file():safe_copy(file,temp/group/file.relative_to(begin))
        files=sorted(f for f in temp.rglob('*') if f.is_file())
        require(sum(f.name=='trace.npz' for f in files)==131 and sum(f.name.endswith('-run.json') for f in files)==131,'jobs')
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
    f=out/'巡检提前量.html'
    with f.open('x',encoding='utf-8') as stream:stream.write(view.render(o/ROOT))
    return sha(f)

def local(o):
    with patch.object(store,'ROOT',ROOT):
        v=store.freeze(o/'备份',sha(o/ROOT/'SHA256SUMS'))
    write(HERE/'锚点.json',v)
    print(v)

def rebuild(o):
    anchor=e.receipts.read(HERE/'锚点.json')
    prior=e.receipts.read(blind.OLD/'锚点.json')
    middle=e.receipts.read(watch.OLD/'锚点.json')
    seventh=e.receipts.read(detour.OLD/'锚点.json')
    eighth=e.receipts.read(vantage.OLD/'锚点.json')
    ninth=e.receipts.read(OLD/'锚点.json')
    backup=o/'备份'
    with tempfile.TemporaryDirectory() as folder:
        out=Path(folder)
        with patch.object(store,'ROOT',ROOT):
            inputs=store._open(backup,out,anchor)
        with patch.object(store,'ROOT',blind.ROOT):
            sixth=store._open(backup,out,middle)
        with patch.object(store,'ROOT',watch.ROOT):
            seventh_input=store._open(backup,out,seventh)
        with patch.object(store,'ROOT',detour.ROOT):
            eighth_input=store._open(backup,out,eighth)
        with patch.object(store,'ROOT',vantage.ROOT):
            ninth_input=store._open(backup,out,ninth)
        old=store.recover(backup,out,prior)
        stage=out/'impact'
        stage.mkdir()
        data=previous.catalog.build(out,out/'reserve.sqlite3',stage)
        require(data['files']==old['restored_paths']==42553 and data['sqlite_sha256']==previous.SQLITE,'previous index')
        chart=previous.clearance.render(out/store.ROOT)
        html=stage/'预警提前量.html'
        with html.open('x') as stream:stream.write(chart)
        require(sha(html)=='b9e6938aa61ae468c3046353b845b196273c1228a17d60a08b7710b272a312aa','prior page')
        with patch.object(store,'ROOT',blind.ROOT):
            mid=store._copy(*sixth)
        prior_out=out/'blind'
        prior_out.mkdir()
        prev=blind.build(out,stage/'巡检.sqlite3',prior_out,mid['manifest_sha256'])
        require(prev['files']==49234 and prev['sqlite_sha256']==sha(watch.OLD/'巡检.sqlite3')
                and blind.page(out,prior_out)==sha(watch.OLD/'盲口观察.html'),'sixth version')
        with patch.object(store,'ROOT',watch.ROOT):
            last=store._copy(*seventh_input)
        last_out=out/'watch'
        last_out.mkdir()
        prev=watch.build(out,prior_out/'巡检.sqlite3',last_out,last['manifest_sha256'])
        require(prev['files']==52538 and prev['sqlite_sha256']==sha(detour.OLD/'巡检.sqlite3')
                and watch.page(out,last_out)==sha(detour.OLD/'候位复盘.html'),'seventh version')
        with patch.object(store,'ROOT',detour.ROOT):
            eight=store._copy(*eighth_input)
        eighth_out=out/'detour'
        eighth_out.mkdir()
        prev=detour.build(out,last_out/'巡检.sqlite3',eighth_out,eight['manifest_sha256'])
        require(prev['files']==54926 and prev['sqlite_sha256']==sha(vantage.OLD/'巡检.sqlite3')
                and detour.page(out,eighth_out)==sha(vantage.OLD/'绕行复盘.html'),'eighth version')
        with patch.object(store,'ROOT',vantage.ROOT):
            nine=store._copy(*ninth_input)
        ninth_out=out/'vantage'
        ninth_out.mkdir()
        prev=vantage.build(out,eighth_out/'巡检.sqlite3',ninth_out,nine['manifest_sha256'])
        require(prev['files']==58844 and prev['sqlite_sha256']==sha(OLD/'巡检.sqlite3')
                and vantage.page(out,ninth_out)==sha(OLD/'观察站复盘.html'),'ninth version')
        with patch.object(store,'ROOT',ROOT):
            note=store._copy(*inputs)
        current=build(out,ninth_out/'巡检.sqlite3',out,note['manifest_sha256'])
        require(current['files']==58844+note['new_paths'] and current['sqlite_sha256']==sha(HERE/'巡检.sqlite3'),'index')
        h=page(out,out)
        require(h==sha(HERE/'巡检提前量.html'),'HTML')
        note.update(current,restored_paths=current['files'],restored_trees=24,rebuilt_pages=14,html_sha256=h,
                  previous_versions=[*old['previous_versions'],old['version'],mid['version'],last['version'],eight['version'],nine['version']],previous_sqlite_sha256=prev['sqlite_sha256'])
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
