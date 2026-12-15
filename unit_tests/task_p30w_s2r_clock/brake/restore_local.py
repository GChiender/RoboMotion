"""Restore a local version to a blank folder and rebuild the catalog from the copied traces."""
from pathlib import Path
import sys,shutil,tempfile,json
from s2r_clock import catalog as cat
import catalog as safety
from s2r_rgb.inputs import sha,require
VERSION='74fb0c468d38d223bcb52d22868861fa848bca9ac63daef4f254bf79bf41811b'
INDEX='1d301d9986f911857483092047e782b5f8e691e8939b7fd30539cf57ea6b947b'
HERE=Path(__file__).resolve().parent


def restore(backup,out):
    index=backup/'仿真增量'/VERSION/'仿真索引.json'
    require(not index.is_symlink() and sha(index)==INDEX,'manifest changed')
    items=json.loads(index.read_text())['files']
    trees=[*cat.TREES,safety.TREE]
    counts=[0]*len(trees)
    for row in items:
        rel=cat.relative(row['source'])
        i=next((i for i,t in enumerate(trees) if rel.is_relative_to(t)),None)
        if i is None:continue
        source=backup/'.仿真对象'/Path(row['destination']).name
        dest=out/rel
        require(not source.is_symlink() and source.is_file() and source.resolve().parent==(backup/'.仿真对象').resolve()
                and dest.resolve().is_relative_to(out.resolve()),'escape')
        dest.parent.mkdir(parents=True,exist_ok=True)
        with source.open('rb') as f,dest.open('xb') as g:shutil.copyfileobj(f,g,1024*1024)
        require(dest.stat().st_size==row['bytes'] and sha(dest)==row['sha256'],'damaged object')
        counts[i]+=1
    require(counts==[244,16,18,11,9,1215],'coverage')
    for folder in [out/t for t in trees]:
        for line in (folder/'SHA256SUMS').read_text().splitlines():
            h,n=line.split('  ',1)
            require(sha(folder/cat.relative(n))==h,'sha256sums')
    derived=out/'derived'
    cat.run(out,derived,out/'index.sqlite3')
    for f in derived.iterdir():require(sha(f)==sha(out/cat.MOTION/'复核索引'/f.name),'catalog '+f.name)
    require(sha(out/'index.sqlite3')==sha(HERE.parent/'update/本轮.sqlite3'),'SQLite mismatch')
    safety.build(out/safety.TREE,out)
    for name in ['巡检.sqlite3','巡检60图.html']:
        require(sha(out/name)==sha(HERE/name),name)
    print('local only',VERSION,counts,sum(counts),'objects verified. Three CSV, count JSON two databases and HTML identical.')


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:restore(Path(sys.argv[1]),Path(tmp))
