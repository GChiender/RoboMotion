"""Add only the sealed synthetic rooms and offline calibration. Fully offline. No network destinations."""
from pathlib import Path
import sys,tempfile,re
from unittest.mock import patch
from s2r_frontier.bundle import safe_copy,require,sha,check
from s2r_impact import archive_local as store
from .catalog import ROOT,build
from .clock import HERE,PIN,PREVIOUS as OLD

from s2r_watch.missions import write

GROUPS=("brake","runclock","yawcam")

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
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix='.check-clock-') as folder:
        temp=Path(folder)/ROOT.name
        for name in ('plan.md','field.md','mission.md','check_env.md','extended.md','跨版.csv','边界.csv'):
            safe_copy(HERE/name,temp/name)
        with (temp/'巡检对照.md').open('x') as fd:
            fd.write((HERE/'巡检对照.md').read_text().replace('](../','](').replace('[交互结果](连续时钟.html)','交互结果由本地恢复程序重建'))
        for receipt in ('预排.json','长测预检.json','单图预检.json','自动预检.json','边界回看.json'):
            safe_copy(HERE/receipt,temp/receipt)
        import json
        physics=96
        for sub in ('runclock/实跑','连续','长队','自动'):
            src=(a if sub=='runclock/实跑' else HERE)/sub
            verify_source(src)
            receipt=json.loads((src/'receipt.json').read_text())
            require(not receipt['device'] and not receipt['authorized'] and receipt['simulation'] and
                    not receipt.get('error') and len(receipt['results'])==len(list(src.rglob('trace.npz'))),'receipt')
            physics+=len(receipt['results'])
            for f in sorted(src.rglob('*')):
                require(not f.is_symlink(),'alias in simulation')
                rel=f.relative_to(src)
                if '日志' in rel.parts or 'log' in rel.parts or f.name in ('selection.tmp','配置.json'):continue
                if f.is_file():safe_copy(f,temp/sub/rel)
        for sub in ('评估edge','评估over','评估fresh','实测','处理','实跑fresh/试验','实跑edge/试验','实跑over/试验','调度','联合核对','长测','延长','长队核对','循环',*GROUPS):
            if sub in GROUPS:
                source=a/sub/'正式'
                prefix=temp/sub/'正式'
                for n in ['plan.md','summary.json','frozen.json','观测冻结.json','时差计划.md','亮度.md','追加.md']:
                    if (a/sub/n).exists():safe_copy(a/sub/n,temp/sub/n)
            else:
                source=HERE/sub
                prefix=temp/sub
            for f in sorted(verify_source(source).rglob('*')):
                require(not f.is_symlink(),'alias')
                if f.is_file() and f.name not in ('selection.tmp','配置.json') and not f.is_relative_to(source/'log'):
                    safe_copy(f,prefix/f.relative_to(source))
        files=sorted(f for f in temp.rglob('*') if f.is_file())
        require(sum(f.name=='trace.npz' for f in files)==physics and sum(f.name.endswith('-rgb.npz') for f in files)==physics,'physics')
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
