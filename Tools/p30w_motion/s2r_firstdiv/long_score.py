"""Equal-weight within frame. Blank event times remain censored."""
from collections import defaultdict
import sys
from pathlib import Path
import numpy as np
from .long_capture import HERE,FILES,FRAMES,read,ref,need

def equal(rows,k):
    need(len(rows)==4 and {r['clip'] for r in rows}==set(FILES),'missing or duplicate')
    x=np.array([float(r[k]) for r in rows])
    need(np.isfinite(x).all(),'invalid')
    return ref.rms(x)

def earliest(rows,k):
    values=[(float(r[k]),r['signal']+'_'+r['axis']) for r in rows if r[k] not in ('',None)]
    if not values:return None,''
    t=min(x for x,label in values)
    return t,'|'.join(sorted(label for x,label in values if x==t))

def hits(rows):
    return sum(r['contact_ms'] not in ('',None) for r in rows)

def summarize(p):
    totals=[];contact=[]
    for src,pre,measure in [('primary','时刻','各轴'),('additional','预跑与关节','补查各轴')]:
        records=read(p/(pre+'.csv'));scores=read(p/(measure+'.csv'))
        groups=defaultdict(list);outcomes=defaultdict(list)
        for r in records:outcomes[(r['frame'],r['mode'])].append(r)
        for r in scores:groups[(r['frame'],r['mode'],r['horizon'])].append(r)
        for (frame,mode,period),rows in groups.items():
            arms={key:equal(rows,key) for key in ('hip','leg8','wheel','gyro','tilt','yaw','yaw_end',
                 'roll_rms','pitch_rms','dv_xy','dv_z')}
            metadata=dict(source=src,frame=frame,mode=mode,horizon=period)
            old=groups[frame,'off',period]
            need({r['clip'] for r in rows}==set(FILES),'all clips')
            for key in ('hip','wheel','tilt','yaw'):
                arms[key+'_wins']=sum(float(q[key])<float(r[key]) for q,r in zip(rows,old,strict=True))
                need(all(q['clip']==r['clip'] for q,r in zip(rows,old)),'order')
            totals.append(dict(**metadata,**arms))
        for (frame,mode),rows in outcomes.items():
            contact.append(dict(source=src,frame=frame,mode=mode,trials=len(rows),hits=hits(rows),
                peak_max=max(float(r['peak_tilt_error']) for r in rows),
                **{k:r['contact_ms'] for r in rows for k in [r['clip']]},
                **{r['clip']+'_3deg':r['tilt3_ms'] for r in rows}))
    first=defaultdict(list)
    for r in read(p/'越线.csv'):
        if r['mode']=='off':first[(r['clip'],r['frame'],r['scale'])].append(r)
    firsts=[]
    for (key,frame,scale),rows in first.items():
        t,n=earliest(rows,'persistent_ms');x,m=earliest(rows,'first_bin_ms')
        leg=[r for r in rows if r['signal'] in ('hip','thigh','calf')]
        lt,ln=earliest(leg,'persistent_ms')
        firsts.append(dict(clip=key,frame=frame,scale=scale,first_bin_ms=x,bin_signals=m,
                           first_hold_ms=t,hold_signals=n,first_leg_ms=lt,leg_signals=ln))
    ref.dump(p/'汇总.csv',totals)
    ref.dump(p/'触地.csv',contact)
    ref.dump(p/'先后.csv',firsts)
if __name__=='__main__':
    p=Path(sys.argv[1])
    need(p.parent==HERE,'output')
    summarize(p)
