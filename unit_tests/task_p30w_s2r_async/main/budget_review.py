"""Independent steady-window budget audit. The first interval is reported separately."""
from pathlib import Path
import sys,csv,json
import numpy as np

src,ref,out=map(Path,sys.argv[1:])
data=[json.loads(x) for x in (src/'full.jsonl').read_text().splitlines()]
with (ref/'相邻.csv').open(encoding='utf-8-sig') as f:
    original=list(csv.DictReader(f))
assert len(data)==5301 and len(original)==5300*6
stamp=np.array([r['stamp_ns'] for r in data],dtype='i8')
guard=np.array([r['conversion_ns'] for r in data],dtype='i8')
service=np.array([r['ready_ns']-r['received_ns'] for r in data],dtype='i8')


def budget(pc):
    cost=(service*pc+99)//100
    accum=np.cumsum(cost)
    ts=np.maximum.accumulate(stamp-np.r_[0,accum[:-1]])+accum
    return stamp[:-1]+230000000-guard[:-1]-ts[1:]


for name,cap,pc in [('cap20',20,100),('cap30',30,100),('cap40',40,100),('cap60',60,100),('goal',30,80)]:
    archived=[int(r['headroom_ns']) for r in original if r['profile']==name]
    np.testing.assert_array_equal(archived,budget(pc)+20000000-1000000*cap)
with out.open('x',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f)
    w.writerow(['service_pct','steady_max_fixed_rx_ns','tightest_seq','boot_max_fixed_rx_ns','breaks_30ms','breaks_30ms_extra5ms','breaks_30ms_extra10ms'])
    for pc in range(50,101):
        all_=budget(pc)
        b=all_[1:]
        row=[pc,min(b),1+int(np.argmin(b)),all_[0],*[sum(b<1000000*k) for k in (30,35,40)]]
        w.writerow(row)
        if pc in (70,75,80,85,90,95,100):print(row)
