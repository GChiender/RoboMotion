"""Seal one local experiment. Existing experiments and production code stay untouched."""
from pathlib import Path
import os, re, sys
from s2r_frontier.bundle import safe_copy, check, require, sha

ROOT = Path('视觉/横穿复核01')
GROUPS = ('开发', '复验', '相位', '净空')
PARTS = ('timing', 'stop', 'budget', 'alarm')


def stage(e, o):
    work = e / '本地校验'
    dest = o / ROOT
    require(dest.resolve() == dest and not dest.exists() and not dest.is_symlink(), 'existing tree')
    work.mkdir(mode=0o700)
    main = e / 'main'
    for name in ['plan.md', 'extension.md', 'recheck.md', '横穿.md']:
        safe_copy(main / name, work / name)
    sources = [(main / (k+s), k+s) for k in GROUPS for s in ('', '核对')]
    sources += [(e / p / '正式', p) for p in PARTS]
    for src, prefix in sources:
        require(src.resolve() == src and src.is_dir(), 'input tree')
        for f in sorted(src.rglob('*')):
            require(not f.is_symlink(), 'alias')
            if f.is_dir():
                continue
            require(f.suffix in {'.md','.npz','.json','.csv','.jsonl'} or
                    re.fullmatch('station[123][.]png', f.name), str(f))
            safe_copy(f, work / prefix / f.relative_to(src))
    files = sorted(p for p in work.rglob('*') if p.is_file())
    require(sum(f.name=='trace.npz' for f in files)==144, 'missing routes')
    with (work / 'SHA256SUMS').open('x') as fp:
        for f in files:
            fp.write(f'{sha(f)}  {f.relative_to(work)}\n')
    print(len(check(work)), sha(work / 'SHA256SUMS'))
    require(not dest.exists() and not dest.is_symlink(), 'collision')
    os.rename(work, dest)


if __name__=='__main__':
    stage(*map(Path,sys.argv[1:]))
