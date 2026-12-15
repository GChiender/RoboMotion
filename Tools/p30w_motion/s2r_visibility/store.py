"""Seal the motion, imaging, map, trajectory and receipt sources before local archival."""
from pathlib import Path
import sys,re
from s2r_frontier.bundle import safe_copy, check, require, sha

ROOT=Path('视觉/交付余量01')
PARTS=('scene','stamp','brake')
GROUPS=('地图','双组','核验','实图','原时序')

def stage(e,o):
    work=e/'本地校验'
    dest=o/ROOT
    require(not dest.exists() and dest.resolve()==dest and not dest.is_symlink(),'existing')
    work.mkdir(mode=0o700)
    for group in PARTS:
        for line in (e/group/'SHA256SUMS').read_text().splitlines():
            digest,filename=line.split('  ',1)
            require(sha(Path(filename))==digest,'branch changed')
    for f in ('plan.md','交付余量.md'):
        safe_copy(e/'main'/f,work/f)
    safe_copy(e/'main/原图/额外耗时.csv',work/'实图/优化前耗时.csv')
    sources=[(e/'main'/g,g) for g in GROUPS]+[(e/g/'正式',g) for g in PARTS]
    for s,g in sources:
        require(s.resolve()==s and s.is_dir(),'link')
        for f in sorted(s.rglob('*')):
            require(not f.is_symlink(),'alias')
            if f.is_dir():continue
            require(f.suffix in {'.md','.npz','.json','.csv','.jsonl'} or
                    re.fullmatch('station[123][.]png',f.name),'excluded '+f.name)
            safe_copy(f,work/g/f.relative_to(s))
    files=sorted(p for p in work.rglob('*') if p.is_file())
    require(sum(f.name=='trace.npz' for f in files)==64,'coverage')
    with (work/'SHA256SUMS').open('x') as fp:
        for f in files:print(sha(f),f.relative_to(work),sep='  ',file=fp)
    print(len(check(work)),sha(work/'SHA256SUMS'))
    require(not dest.exists() and not dest.is_symlink(),'immutable')
    work.rename(dest)

if __name__=='__main__':stage(*map(Path,sys.argv[1:]))
