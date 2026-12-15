"""Recompute frozen offline evidence in a new folder or compare it in temporary storage."""
from tempfile import TemporaryDirectory
from pathlib import Path
import sys
from .tiles_source import fit,HERE
from .tiles_run import run
from .tiles_summary import summarize
from .tiles_extend import run as extra
from s2r_interleave.repeat_sim import digest,check

def reproduce(dest,verify=False):
    fit(dest)
    run(dest)
    summarize(dest)
    extra(dest)
    tables=sorted(dest.glob('*.csv'))
    check(len(tables)==15,'incomplete tables')
    if verify:
        for f in tables:
            check(digest(f)==digest(HERE/'正式'/f.name),f.name)
        print('MATCH 15 tables')
    else:
        print('generated',len(tables))

if __name__=='__main__':
    if sys.argv[1]=='verify':
        with TemporaryDirectory() as d:reproduce(Path(d),True)
    else:
        target=Path(sys.argv[1])
        target.mkdir()
        reproduce(target)
