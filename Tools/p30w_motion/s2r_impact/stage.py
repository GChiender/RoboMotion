"""Seal this offline experiment without including input JPEGs or private working files."""
from pathlib import Path
import sys
from .archive_local import ROOT
from s2r_frontier.bundle import safe_copy,check,require,sha
from .run import HERE

def stage(o):
    a=HERE.parent
    dest=o/ROOT
    require(dest.parent.is_dir() and dest.resolve()==dest and not dest.exists(),'target')
    work=a/'归集'
    work.mkdir(mode=0o700)
    for group in ('axle','stream','archive','view'):
        for line in (a/group/'SHA256SUMS').read_text().splitlines():
            h,f=line.split('  ',1)
            require(sha(Path(f))==h,'changed '+f)
    for name in ('突现与预警.md','plan.md','contact.md','near.md','warning.md','抽查.json'):
        safe_copy(HERE/name,work/name)
    for group in ('全程','轮地','近距','核验','预警','stream','axle'):
        start=a/group/'正式' if group in ('axle','stream') else HERE/group
        require(start.resolve()==start and start.is_dir(),'source')
        for f in sorted(start.rglob('*')):
            require(not f.is_symlink(),'link')
            if f.is_file():safe_copy(f,work/group/f.relative_to(start))
    files=sorted(f for f in work.rglob('*') if f.is_file())
    require(sum(f.name=='trace.npz' for f in files)==256 and sum(f.suffix=='.png' for f in files)==768,'incomplete')
    with (work/'SHA256SUMS').open('x') as stream:
        for f in files:print(sha(f),f.relative_to(work),sep='  ',file=stream)
    require(len(check(work))==len(files),'hash')
    require(not dest.exists() and not dest.is_symlink(),'append only')
    work.rename(dest)
    print(len(files),sha(dest/'SHA256SUMS'))

if __name__=='__main__':stage(Path(sys.argv[1]))
