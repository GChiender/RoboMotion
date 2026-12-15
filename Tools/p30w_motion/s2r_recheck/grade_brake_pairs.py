"""Report actual crossing times and positions rather than assuming equal exposure."""
from pathlib import Path
import csv,sys
import numpy as np
from .grade_check import require,export


def at(q,ms):
    require(ms%20==0 and 20<=ms<=20*len(q),'invalid trigger timestamp')
    return q[ms//20-1,:2]


def run(old,new):
    folder=new/'复验'
    with (folder/'配对.csv').open(encoding='utf-8-sig') as f:
        pairs=[r for r in csv.DictReader(f) if r['split']=='check']
    rows=[]
    for p in pairs:
        t=[int(p[k+'_trigger_ms']) for k in ('base','new')]
        xy=[]
        for part,base,ms in zip(('base','new'),(old,new),t,strict=True):
            with np.load(base/p[part+'_trace']) as z:
                xy.append(at(z['plant'],ms))
        delta=float(np.linalg.norm(xy[1]-xy[0])*1000)
        rows.append(dict(layout=p['layout'],terrain=p['terrain'],old_ms=t[0],new_ms=t[1],equal_time=t[0]==t[1],
                xy_distance_mm=delta,old_x=xy[0][0],old_y=xy[0][1],new_x=xy[1][0],new_y=xy[1][1],
                old_stop_ms=p['base_stop_ms'],new_stop_ms=p['new_stop_ms'],old_pass=p['base_strict'],
                new_pass=p['new_strict'],old_mm=float(p['base_stop_m'])*1000,new_mm=float(p['new_stop_m'])*1000))
    assert len(rows)==16
    export(folder/'触发位置.csv',rows)
    for match in (True,False):
        subset=[r for r in rows if r['equal_time']==match]
        print(match,len(subset),sum(int(r['old_pass']) for r in subset),sum(int(r['new_pass']) for r in subset),
              max(r['xy_distance_mm'] for r in subset))


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
