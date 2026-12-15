"""Seal the motion, imaging, map, trajectory and receipt sources before local archival."""
from pathlib import Path
import sys,re
from s2r_frontier.bundle import safe_copy, check, require, sha

ROOT=Path('视觉/横穿余量01')
PARTS=('cam','rr','fast')
GROUPS=('地图','三组','轮地','核验','压力','排队','实图','训练组')

def stage(e,o):
    work=e/'本地校验'
    dest=o/ROOT
    require(not dest.exists() and dest.resolve()==dest and not dest.is_symlink(),'existing')
    work.mkdir(mode=0o700)
    for group in PARTS:
        for line in (e/group/'SHA256SUMS').read_text().splitlines():
            digest,filename=line.split('  ',1)
            require(sha(Path(filename))==digest,'branch changed')
    for f in ('plan.md','巡检与制动.md','transfer.md','环境目录.csv'):
        safe_copy(e/'main'/f,work/f)

    sources=[(e/'main'/g,g) for g in GROUPS]+[(e/g/'正式',g) for g in PARTS]
    for s,g in sources:
        require(s.resolve()==s and s.is_dir(),'link')
        for f in sorted(s.rglob('*')):
            require(not f.is_symlink(),'alias')
            if f.is_dir():continue
            require(f.suffix in {'.md','.npz','.json','.csv','.jsonl'} or
                    re.fullmatch('station[123][.]png',f.name),'excluded '+f.name)
            target=work/g/f.relative_to(s)
            if f.name=='运动对时.md':
                target.parent.mkdir(parents=True,exist_ok=True)
                with target.open('x') as stream:
                    stream.write(f.read_text().replace('../姿态对照.html',str(e/'cam/姿态对照.html')))
            elif g=='rr' and f.name=='冻结.json':
                # The numerical pipeline called its digest manifest token. Rebuild the
                # public archive field only from the known plans, training files and code.
                import json
                from . import rr_fit
                data=json.loads(f.read_text())
                hashes=rr_fit.token(s)
                require(data.pop('token')==hashes,'development signature')
                data.update(input_sha256=hashes,original_sha256=sha(f))
                target.parent.mkdir(parents=True,exist_ok=True)
                with target.open('x') as stream:
                    json.dump(data,stream,ensure_ascii=False,indent=2)
            else:safe_copy(f,target)
    files=sorted(p for p in work.rglob('*') if p.is_file())
    require(sum(f.name=='trace.npz' for f in files)==88,'coverage')
    with (work/'SHA256SUMS').open('x') as fp:
        for f in files:print(sha(f),f.relative_to(work),sep='  ',file=fp)
    print(len(check(work)),sha(work/'SHA256SUMS'))
    require(not dest.exists() and not dest.is_symlink(),'immutable')
    work.rename(dest)

if __name__=='__main__':stage(*map(Path,sys.argv[1:]))
