"""Add only the sealed synthetic rooms and offline calibration. Fully offline. No network destinations."""
from pathlib import Path
import sys,tempfile,re
from unittest.mock import patch
from s2r_frontier.bundle import safe_copy,require,sha,check
from s2r_impact import archive_local as store
from .catalog import ROOT,build
from .roll import HERE,PIN
from s2r_station import archive as parent
from s2r_watch.missions import write
OLD=parent.HERE
GROUPS=("encoder","mitplant","witness")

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
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix='.check-wheelhold-') as folder:
        temp=Path(folder)/ROOT.name
        for name in ("plan.md","巡检计划.md","变速计划.md","轮速保持.md"):
            if name=='轮速保持.md':
                # Subreports move alongside the main report in this archive.
                temp.mkdir(exist_ok=True)
                with (temp/name).open('x',encoding='utf8') as stream:
                    stream.write((HERE/name).read_text().replace('](../',']('))
            else:
                safe_copy(HERE/name,temp/name)
        for group in ("校验","回场","对照",*GROUPS):
            if group in GROUPS:
                for note in (a/group).glob('*.md'):safe_copy(note,temp/group/note.name)
            begin=verify_source(a/group/'正式' if group in GROUPS else HERE/group)
            for file in sorted(begin.rglob('*')):
                require(not file.is_symlink(),'symlink')
                if not file.is_file():continue
                out=temp/group/('正式' if group in GROUPS else '')/file.relative_to(begin)
                if group=='mitplant' and file.name=='凭据.json':
                    # Local provenance file is excluded by the archive policy. Publish
                    # measured counts and source hashes only. No capture paths.
                    import json
                    obj=json.loads(file.read_text())
                    info={k:obj[k] for k in ('urdf','same_input_trials','same_input_steps','open_loop_runs','open_loop_steps')}
                    info['input_sha256']=sorted(obj['source'].values())
                    require(all(re.fullmatch('[0-9a-f]{64}',v) for v in [info['urdf'],*info['input_sha256']]),'source hash')
                    require(all(type(info[k]) is int for k in info if k.endswith(('runs','steps','trials'))),'counts')
                    write(out.with_name('步数与输入摘要.json'),dict(info,local_file_sha256=sha(file)))
                    continue
                if file.suffix=='.md' and group in GROUPS:
                    def link(m):
                        resolved=(file.parent/m[1]).resolve(strict=True)
                        require(resolved.is_relative_to(HERE.parents[2]),'link out of tree')
                        return ']('+str(resolved)+')'
                    out.parent.mkdir(exist_ok=True,parents=True)
                    with out.open('x',encoding='utf8') as fd:
                        fd.write(re.sub(r'\]\((\.\./[^)]+)\)',link,file.read_text()).replace('(凭据.json) 列出输入摘要和模型版本','(步数与输入摘要.json) 列出输入摘要和步数，完整版本清单保存在本地'))
                else:safe_copy(file,out)
        begin=verify_source(a/"witness/物理")
        for f in sorted(begin.rglob("*")):
            require(not f.is_symlink(),"symlink")
            if f.is_file() and f.suffix!=".log":safe_copy(f,temp/"witness/物理"/f.relative_to(begin))
        files=sorted(f for f in temp.rglob('*') if f.is_file())
        require(sum(f.name=="trace.npz" for f in files)==50 and sum(f.name.endswith("-rgb.npz") for f in files)==50,'jobs')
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
