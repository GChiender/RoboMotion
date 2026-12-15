"""Restore a local version to a blank folder and rebuild the catalog from the copied traces."""
from pathlib import Path
import sys,shutil,tempfile,json
from s2r_frontier import catalog as cat,bundle as supplement
from . import board,store,catalog
from s2r_rgb.inputs import sha,require
VERSION='37926132f5bc8428af2686b3c89bd40ba2d900b83bf182df3210c357c5cbb0f8'
INDEX='03f98b102261606227d93728efa883f64322d917916b1de0aef39cfc885ba6e3'
HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_arrival/main'
TREES=[*cat.TREES,store.BASE,store.ROOT]
SIZES=[*cat.SIZES,3752,5935]


def restore(backup,out):
    for d in (backup,backup/'仿真增量',backup/'仿真增量'/VERSION,backup/'.仿真对象'):
        require(d.is_dir() and not d.is_symlink(),'unsafe backup folder')
    index=backup/'仿真增量'/VERSION/'仿真索引.json'
    require(not index.is_symlink() and sha(index)==INDEX,'manifest changed')
    items=json.loads(index.read_text())['files']
    counts=[0]*len(TREES)
    for row in items:
        rel=cat.relative(row['source'])
        i=next((i for i,t in enumerate(TREES) if rel.is_relative_to(t)),None)
        if i is None:continue
        source=backup/'.仿真对象'/Path(row['destination']).name
        dest=out/rel
        require(not source.is_symlink() and source.is_file() and source.resolve().parent==(backup/'.仿真对象').resolve()
                and dest.resolve().is_relative_to(out.resolve()),'escape')
        dest.parent.mkdir(parents=True,exist_ok=True)
        with source.open('rb') as f,dest.open('xb') as g:shutil.copyfileobj(f,g,1024*1024)
        require(dest.stat().st_size==row['bytes'] and sha(dest)==row['sha256'],'damaged object')
        counts[i]+=1
    require(counts==SIZES,'coverage')
    for folder in [out/t for t in TREES]:
        for line in (folder/'SHA256SUMS').read_text().splitlines():
            h,n=line.split('  ',1)
            require(sha(folder/cat.relative(n))==h,'sha256sums')

    cat.run(out,out/'base.sqlite3')
    supplement.index(out/store.BASE,out/'base.sqlite3',out/'combo.sqlite3')
    catalog.index(out,out/'combo.sqlite3',out/'full.sqlite3')
    require(sha(out/'full.sqlite3')==sha(HERE/'巡检.sqlite3'),'SQLite mismatch')
    board.write(out,out/'restored.html')
    require(sha(out/'restored.html')==sha(HERE/'巡检对照.html'),'viewer mismatch')
    print('local only',VERSION,counts,sum(counts),'objects verified. Fifteen manifests checked. SQLite and HTML identical.')


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:restore(Path(sys.argv[1]),Path(tmp))
