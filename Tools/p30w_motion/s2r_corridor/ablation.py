"""Pair P30W hold candidates with the calibrated observer. Never leave simulation."""
import sys
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from pathlib import Path
from . import relative,routes
from .routes import old,mount,TEST,load,write,sha,require
from s2r_drift.run import watch

KNOWN=('P04','P11','P19')
REGRESSION=('P30','P38','P43','P67','P81','P84','P90')
FAULTS=('P04','P19','P84','P90')

def joblist():
    return [(k,'normal') for k in KNOWN+REGRESSION]+[(k,c) for k in FAULTS for c in ('common','common_slow')]


def trial(args):
    out,cam,site,c=args
    with patch.object(watch,'Bounded',relative.Relative),mount.mount(45):
        entry=old.run((out/'45',cam,site,'DW','sr9',c))
    return dict(deg=45,entry=entry)


def main(data,source,cam,prior,out):
    maps,info=routes.prepare(data,source,cam,prior)
    jobs=joblist()
    out.mkdir()
    write(out/'冻结.json',dict(**info,grid=jobs,plan=sha(TEST/'relative.md'),script=sha(Path(__file__)),
          method=sha(Path(relative.__file__)),mount=sha(Path(mount.__file__)),model='sr9',deg=45,surface='DW'))
    for c in ('normal','common','common_slow'):
        path=out/'45'/c/('normal' if c=='normal' else 'common')/'bounded'
        (path/'DW'/'ramp').mkdir(parents=True)
        write(path/'地图.json',maps)
    with ProcessPoolExecutor(7) as pool:
        results=list(pool.map(trial,[(out,cam,*k) for k in jobs]))
    write(out/'运行.json',results)


if __name__=='__main__':main(*map(Path,sys.argv[1:]))
