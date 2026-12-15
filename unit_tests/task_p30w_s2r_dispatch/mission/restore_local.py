"""Restore a local version to a blank folder and rebuild the catalog from the copied traces."""
from pathlib import Path
import sys,shutil,tempfile,json
from s2r_dispatch import catalog as cat,view
from s2r_rgb.inputs import sha,require
VERSION='9f02aebaa163e0f18711610601f6df8afe987d3a994bd01f200ef415b2c44e40'
INDEX='80adedd3288bf8959a90a10960c19b50680f4923b17f3ce859bdae3451e413c3'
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
    require(counts==[3215,17,126,25],'coverage')
    for folder in [out/t for t in cat.TREES]:
        for line in (folder/'SHA256SUMS').read_text().splitlines():
            h,n=line.split('  ',1)
            require(sha(folder/cat.relative(n))==h,'sha256sums')
    cat.run(out,out/'index.sqlite3')
    require(sha(out/'index.sqlite3')==sha(HERE/'本轮.sqlite3'),'SQLite mismatch')
    view.write(out/cat.MOTION,out/'viewer.html')
    require(sha(out/'viewer.html')==sha(HERE/'巡检轨迹.html'),'viewer mismatch')
    print('local only',VERSION,counts,sum(counts),'objects verified. Four manifests checked. SQLite and HTML identical.')


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:restore(Path(sys.argv[1]),Path(tmp))
