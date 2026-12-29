"""Frozen long-gap analytic regressions. No changes to archived groups."""
from pathlib import Path
import sys
import numpy as np
from measure import ROOT,rows,tl
from settle import Transfer
from check_grid import grid
from trials import cases
from baseline.short_history import key

if __name__=='__main__':
    out=ROOT/sys.argv[1];out.mkdir(parents=True,exist_ok=True)
    for group in sys.argv[2:]:
        path=out/f'{group}.csv'
        grid(path,group,Transfer,'transfer')
        data=rows(path)
        assert sorted(map(key,data))==sorted(cases(group))
        old=rows(ROOT.parent/'task_p30w_reversal_g05'/'verified'/path.name)
        a={key(r):r for r in old}
        assert len(data)==len(old)==len(a)
        print(group,'changed histories',sum({**r,'branch':''}!={**a[key(r)],'branch':''}for r in data),
              'pre',sum(int(d['pre'])for d in data),'refs',max(abs(float(d['ref_change_deg']))for d in data),flush=True)
