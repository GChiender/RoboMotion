"""Restore a local version to a blank folder and rebuild the catalog from the copied traces."""
from pathlib import Path
import sys,shutil,tempfile,json,subprocess
from s2r_contact import catalog as cat
from s2r_rgb.inputs import sha,require
VERSION='8c9e9fad6a14048ef1de7330fd0c70f9ed1b3655c8ede0d644e78486f52f41e1'
INDEX='eb6a378a8ebdb271efba615f1760c7be650bc0e88b6f976ea2883196ba4670f1'
HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]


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
    require(counts==[298,29,514,139,237,17],'coverage')
    for folder in [out/cat.MOTION,*[out/x for x in cat.VISUAL[:3]]]:
        for line in (folder/'SHA256SUMS').read_text().splitlines():
            h,n=line.split('  ',1)
            require(sha(folder/cat.relative(n))==h,'sha256sums')
    pol=cat.load(out/cat.PARTS/'manifest.json')
    rgb=cat.load(out/cat.VISUAL[-1]/'hashes.json')
    for base,entries in [(out/cat.PARTS,pol['sha256']),(REPO,pol['code']),(REPO,rgb['workspace'])]:
        for p,h in entries.items():require(sha(base/cat.relative(p))==h,'dependency '+p)
    for p,h in rgb['vision'].items():
        base=out if (out/'视觉'/p).is_file() else backup.parent
        require(sha(base/'视觉'/cat.relative(p))==h,'vision '+p)
    subprocess.run([sys.executable,'-B',str(HERE.parent/'grade/dual/recover.py'),str(out/'视觉')],check=True)
    derived=out/'derived'
    cat.run(out,derived,out/'index.sqlite3')
    for f in derived.iterdir():require(sha(f)==sha(out/cat.MOTION/'复核索引'/f.name),'catalog '+f.name)
    require(sha(out/'index.sqlite3')==sha(HERE/'本轮.sqlite3'),'SQLite mismatch')
    print('local only',VERSION,counts,sum(counts),'objects verified. Five CSV, count JSON and SQLite identical.')


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:restore(Path(sys.argv[1]),Path(tmp))
