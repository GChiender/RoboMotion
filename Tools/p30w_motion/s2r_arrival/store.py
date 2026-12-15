"""Append only. Assemble a single immutable data folder and verify before publishing it locally."""
from pathlib import Path
import sys
from s2r_frontier.bundle import safe_copy,check,sha,require
ROOT=Path('视觉/停车航向01')
BASE=Path('视觉/接近串联01')
GROUPS={
 'main':('训练','提前修正','提前核验','停车补偿','停车核验','限时补偿','限时核验','双地面','双核验','补测','补核验','对比'),
 'contact':('正式',),
 'drift':('pilot','early','events','fork2','check'),
 'stress':('fork','check','watch'),
 'long':('clock','replay','delivery','links','native','runs','summary')}
def inventory(evidence):
    for name,dirs in GROUPS.items():
        root=evidence/name
        prefix=Path('.') if name=='main' else Path(name)
        for sub in dirs:
            require((root/sub).is_dir() and not (root/sub).is_symlink(),'folder '+sub)
            for f in sorted((root/sub).rglob('*')):
                require(not f.is_symlink(),'link')
                if f.is_file():yield f,prefix/f.relative_to(root)
        for f in sorted(root.glob('*')):
            if f.is_file() and (f.suffix in ('.csv','.md') or name=='drift' and f.name=='early.json' or name=='stress' and f.name=='summary.json'):
                yield f,prefix/f.name

def seal(o,ke):
    target=o/ROOT
    require(not target.exists() and not target.is_symlink(),'immutable folder exists')
    staging=ke/'本地校验'
    staging.mkdir()
    for src,rel in inventory(ke):
        require(src.suffix in {'.npz','.json','.jsonl','.csv','.png','.md'} and src.resolve().is_relative_to(ke.resolve()),'file '+str(rel))
        safe_copy(src,staging/rel)
    with (staging/'SHA256SUMS').open('x') as out:
        for f in sorted(staging.rglob('*')):
            if f.is_file() and f.name!='SHA256SUMS':print(sha(f),f.relative_to(staging),sep='  ',file=out)
    records=check(staging)
    for src,rel in inventory(ke):require(sha(src)==records[staging/rel],'changed '+str(rel))
    require(not target.exists() and not target.is_symlink(),'target')
    staging.rename(target)
    print('Sealed locally',len(records),sha(target/'SHA256SUMS'),flush=True)
if __name__=='__main__':seal(*map(Path,sys.argv[1:]))
