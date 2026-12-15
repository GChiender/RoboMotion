"""Independent timestamp and endpoint evidence audit."""
import sys
from pathlib import Path
import numpy as np
from . import stand_check as c
from .stand import require,sha,csv_out,g


def matches(series,value,ms):
    return (ms in (None,'') or (float(ms)*2).is_integer()) and c.matches(series,value,ms)


def examine(root):
    rows=c.read(root/'试次.csv')
    for r in rows:
        key='_'.join(r[k] for k in ('surface','model','mode'))
        file=root/(key+'.npz')
        require(sha(file)==r['sha'],'hash')
        with np.load(file) as z:
            motion=z['motion']
            speed=(motion[:,3:]/[.01,.05]).max(1)
            for trace,threshold,k in [(motion[:,0],80,'first80_ms'),(motion[:,1],5,'first5deg_ms'),
                    (speed,1,'first_fast_ms')]:
                require(matches(trace,threshold,r[k]),'time grid')
            if r['last_fast_ms']:
                t=float(r['last_fast_ms'])
                require((t*2).is_integer() and np.flatnonzero(speed>1)[-1]==int((t-.5)//20),'end')
            require(c.still(z['tail'])==bool(int(r['quiet_tail'])),'tail')
    return rows


def main(path):
    g.d.offline();data=examine(path);edge=examine(path/'临界补测')
    totals=[]
    for k,rows in (('base',data[:32:2]),('zero',data[1:32:2]),('bias',data[32:]),('extra',edge)):
        a=dict(group=k,trials=len(rows),seconds=sum(int(r['end_ms']) for r in rows)*.001,
            complete=sum(r['reason']=='complete' for r in rows),tail_only=sum(int(r['quiet_tail']) for r in rows),
            tail_and_pose=sum(int(r['tail_hold']) for r in rows),continuous=sum(int(r['continuous']) for r in rows),
            no_contact_gap_and_tail_pose=sum(int(r['tail_hold']) and not int(r['lost_contact_samples']) for r in rows),
            first80=sum(bool(r['first80_ms']) for r in rows),limited_steps=sum(int(r['over60']) for r in rows))
        totals.append(a);print(a)
    csv_out(path/'汇总.csv',totals)


if __name__=='__main__':main(Path(sys.argv[1]))
