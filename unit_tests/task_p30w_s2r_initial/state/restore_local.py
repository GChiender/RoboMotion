"""Restore a local version to a blank folder and rebuild the catalog from the copied traces."""
from pathlib import Path
import sys,shutil,tempfile,json
from s2r_initial import registry as cat
from s2r_rgb.inputs import sha,require
VERSION='d7084703b96728df22d321d822a96714d598343b0702980720d921fe016547e0'
INDEX='e53b20c2a16ba4769988b2191c0057ca2640e7da9f75dd607ee24b1fe6c7408c'
HERE=Path(__file__).resolve().parent


def restore(backup,out):
    index=backup/'仿真增量'/VERSION/'仿真索引.json'
    require(not index.is_symlink() and sha(index)==INDEX,'manifest changed')
    items=json.loads(index.read_text())['files']
    counts=[0]*len(cat.TREES)
    for row in items:
        rel=cat.relative(row['source'])
        i=next((i for i,t in enumerate(cat.TREES) if rel.is_relative_to(t)),None)
        if i is None:continue
        source=backup/'.仿真对象'/Path(row['destination']).name
        dest=out/rel
        require(not source.is_symlink() and source.is_file() and source.resolve().parent==(backup/'.仿真对象').resolve()
                and dest.resolve().is_relative_to(out.resolve()),'escape')
        dest.parent.mkdir(parents=True,exist_ok=True)
        with source.open('rb') as f,dest.open('xb') as g:shutil.copyfileobj(f,g,1024*1024)
        require(dest.stat().st_size==row['bytes'] and sha(dest)==row['sha256'],'damaged object')
        counts[i]+=1
    require(counts==[196,49,17,1400,131,128,643],'coverage')
    for folder in [out/t for t in cat.TREES]:
        for line in (folder/'SHA256SUMS').read_text().splitlines():
            h,n=line.split('  ',1)
            require(sha(folder/cat.relative(n))==h,'sha256sums')
    derived=out/'derived'
    cat.run(out,out/'patrol.sqlite3')
    require(sha(out/'patrol.sqlite3')==sha(HERE/'巡检.sqlite3'),'patrol database changed')
    cat.c.run(out,derived,out/'index.sqlite3')
    for f in derived.iterdir():require(sha(f)==sha(out/cat.MOTION/'复核索引'/f.name),'catalog '+f.name)
    require(sha(out/'index.sqlite3')==sha(HERE/'本轮.sqlite3'),'SQLite mismatch')
    print('local only',VERSION,counts,sum(counts),'objects verified. Three CSV, count JSON and two SQLite files identical.')


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:restore(Path(sys.argv[1]),Path(tmp))
