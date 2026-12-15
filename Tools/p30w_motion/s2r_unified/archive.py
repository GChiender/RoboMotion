"""Add only the sealed synthetic rooms and offline calibration. Fully offline. No network destinations."""
from pathlib import Path
import sys,tempfile,re
from unittest.mock import patch
from s2r_frontier.bundle import safe_copy,require,sha,check
from s2r_impact import archive_local as store
from .catalog import ROOT,build
from .run import HOME as HERE,PARENT as PIN
from s2r_frameguard import archive as parent
from s2r_watch.missions import write
OLD=parent.HERE
GROUPS=("motion","real","pipe","periodic")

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
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix='.check-aisle-') as folder:
        temp=Path(folder)/ROOT.name
        for name in ("plan.md","long.md","wait.md","record.md","expand.md","bounds.md","plan_queue.md","排单依据.json","新布局.json","联合复核.md"):
            if name=='联合复核.md':
                # Subreports move alongside the main report in this archive.
                temp.mkdir(exist_ok=True)
                with (temp/name).open('x',encoding='utf8') as stream:
                    stream.write((HERE/name).read_text().replace('](../',']('))
            else:
                safe_copy(HERE/name,temp/name)
        for group in ("试验","恢复/试验","恢复/巡检","时钟","巡检","调度",*GROUPS):
            if group in GROUPS:
                for note in (a/group).glob('*.md'):safe_copy(note,temp/group/note.name)
            if group=='real':
                safe_copy(a/group/'summary.json',temp/group/'summary.json')
                for extra in ('长周期','单路复核'):
                    for src in verify_source(a/group/extra).rglob('*'):
                        require(not src.is_symlink(),'symlink')
                        if src.is_file():safe_copy(src,temp/group/src.relative_to(a/group))
            begin=verify_source(a/group/'正式' if group in GROUPS else HERE/group)
            for file in sorted(begin.rglob('*')):
                if group.endswith("试验") and file.is_relative_to(begin/"log"):continue
                require(not file.is_symlink(),'symlink')
                if not file.is_file():continue
                if group=='periodic' and file.name=='本机配置.csv':
                    # Configuration references remain in the offline workspace only.
                    continue
                out=temp/group/('正式' if group in GROUPS else '')/file.relative_to(begin)
                if file.suffix=='.md' and group in GROUPS:
                    def link(m):
                        resolved=(file.parent/m[1]).resolve(strict=True)
                        require(resolved.is_relative_to(HERE.parents[2]),'link out of tree')
                        return ']('+str(resolved)+')'
                    out.parent.mkdir(exist_ok=True,parents=True)
                    with out.open('x',encoding='utf8') as fd:
                        text=file.read_text()
                        if group=='periodic':
                            text=text.replace('[本机配置及行号](本机配置.csv)','本机配置及行号（仅本地工作树保存，未加入备份）')
                        fd.write(re.sub(r'\]\((\.\./[^)]+)\)',link,text))
                else:safe_copy(file,out)
        files=sorted(f for f in temp.rglob('*') if f.is_file())
        require(sum(f.name=="trace.npz" for f in files)==512 and sum(f.name.endswith("-rgb.npz") for f in files)==512,'jobs')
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
