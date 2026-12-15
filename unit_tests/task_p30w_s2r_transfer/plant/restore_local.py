"""Verify the five new trees from the archived immutable objects, not the original outputs."""
from pathlib import Path
import json,shutil,tempfile,sys
from s2r_transfer import catalog
from s2r_rgb.inputs import require,sha

VERSION='a9acea5c1710749dfc9d2fa88fdf62a86297b533fdd34969d5b520d8e130d032'
EXP=Path('原厂策略闭环/时钟与执行响应01')


def replay(backup,root):
    index=backup/'仿真增量'/VERSION/'仿真索引.json'
    manifest=json.loads(index.read_text())
    trees=[EXP,*[Path('视觉')/n for n in catalog.BATCHES]]
    counts=[0]*len(trees)
    for r in manifest['files']:
        rel=Path(r['source'])
        require(not rel.is_absolute() and '..' not in rel.parts,'source')
        if rel.parent.parent==Path('.'):continue
        group=next((i for i,t in enumerate(trees) if rel.is_relative_to(t)),None)
        if group is None:continue
        src=backup/'.仿真对象'/Path(r['destination']).name
        dest=root/rel
        require(not src.is_symlink() and src.is_file() and src.resolve().parent==(backup/'.仿真对象').resolve()
                and dest.resolve().is_relative_to(root.resolve()),'file')
        dest.parent.mkdir(parents=True,exist_ok=True)
        with src.open('rb') as inp,dest.open('xb') as out:shutil.copyfileobj(inp,out,1024*1024)
        require(dest.stat().st_size==r['bytes'] and sha(dest)==r['sha256'],'integrity')
        counts[group]+=1
    require(sum(counts)==612,'incomplete scope')
    for folder in [root/EXP,root/'视觉/参考超期01']:
        for line in (folder/'SHA256SUMS').read_text().splitlines():
            digest,name=line.split('  ',1)
            p=folder/name
            require(p.resolve().is_relative_to(folder.resolve()) and sha(p)==digest,'manifest')
    catalog.run(root/'视觉',root/EXP,root/'derived',root/'derived.sqlite3')
    for name in ('巡检168.csv','逐轴320.csv'):
        require(sha(root/'derived'/name)==sha(root/EXP/'本轮索引'/name),'derived catalog')
    require(sha(root/'derived.sqlite3')==sha(Path(__file__).with_name('本轮.sqlite3')),'sqlite mismatch')
    print('local restore',VERSION,counts,'derived sqlite and both CSV identical')


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as folder:replay(Path(sys.argv[1]),Path(folder))
