"""Post-hoc clock discrimination. Keep the C-based scale unchanged."""
from .echo import readout,detect,MS
from .echo_source import pinned,packets,cut,require,read,WHEELS
from s2r_driveclock.spec import write
from collections import defaultdict
from pathlib import Path
import json,sys
import numpy as np

def bracket(rows,point=5_000_000):
    """Exactly the same vector of inclusion bits in the returned half-open cell."""
    if not len(rows) or any(l>=r for l,r in rows):
        raise ValueError('bad intervals')
    endpoints=[t for pair in rows for t in pair]
    return (max((x for x in endpoints if x<point),default=None),
            min((x for x in endpoints if x>=point),default=None),
            sum(l<point<=r for l,r in rows))

def intervals(label,rows):
    out=[]
    for tight in [0,1]:
        pairs=[(int(r['prior_ns']),int(r['first_ns'])) for r in rows
            if r['first_ns'] and (not tight or int(r['two_levels']))]
        for d in [0,2,4,4.25,4.5,4.75,5,5.25,5.5,6]:
            low,high,n=bracket(pairs,int(d*MS))
            out.append(dict(session=label,two_level_subset=tight,trial_ms=d,observed=len(pairs),
                covered=n,uncovered=len(pairs)-n,same_set_after_ns=low,same_set_through_ns=high))
    return out

def packets_near(row,data,t,x,a,b,scale):
    event=int(row['event_ns'])
    mt,m,mh,mfile=data['target']
    st,_,sh,sfile=data['state']
    j=WHEELS.index(row['axis'])
    idx=mt.searchsorted(event)
    i=idx-1
    while i>0 and np.array_equal(m[i-1,j,1:6],m[i,j,1:6]):i-=1
    require(0<i and mt[i-1]>=mt[i]-4*MS,'prior support')
    u=readout(x[:,1],x[:,2],scale,a[2]+3*a[1],b[2]+3*b[1])
    events=[]
    for h,r in enumerate(t):
        state=st.searchsorted(r)
        before=mt.searchsorted(r,'right')-1
        old,new=m[before,j,1:3]
        k=mt.searchsorted(event+18*MS)
        window=mh[mt.searchsorted(event-18*MS,'right')-1:k+1]
        events.append(dict(session=row['session'],clip=row['clip'],axis=row['axis'],event_ns=event,
            host_gap=int(row['host_gap']),null_first_ns=row['null_first_ns'],previous_target_ns=int(mt[i]),
            previous_speed=float(m[i-1,j,1]),previous_ff=float(m[i-1,j,2]),
            mt_max_host_gap_ns=int(np.diff(window).max()),state_ns=int(r),relative_ns=int(r-event),
            state_host_gap_ns=int(sh[state]-sh[state-1]),state_gap_ns=int(st[state]-st[state-1]),
            target_ns=int(mt[before]),target_speed=float(old),target_ff=float(new),feedback_speed=float(x[h,1]),
            effort=float(x[h,2]),normalized=float(u[h]),state_file=int(sfile[state]),target_file=int(mfile[before])))
    return events

def check(dest):
    scale,hashes,sources=pinned()
    log=read(dest/'逐项.csv')
    bounds=[]
    sensitivity=[]
    exceptional=[]
    for label in ('C','D'):
        rows=[r for r in log if r['session']==label]
        bounds.extend(intervals(label,rows))
        data=packets(label,hashes,sources)
        sets=defaultdict(list)
        for row in rows:
            event=int(row['event_ns'])
            t,x,a,b,_=cut(data,event,row['axis'])
            if row['null_first_ns'] or int(row['host_gap']):
                exceptional.extend(packets_near(row,data,t,x,a,b,scale))
            for alpha in [.45,scale,.50,.55,1.]:
                z=readout(x[:,1],x[:,2],alpha,a[2]+3*a[1],b[2]+3*b[1])
                positive=detect(t,z,event)
                negative=detect(t,z,event-10*MS)
                if alpha==scale:
                    require(positive[2]==(int(row['first_ns']) if row['first_ns'] else None),'replay mismatch')
                sets[alpha].append((positive,negative))
        for alpha,items in sets.items():
            seen=[r[2] for r,_ in items if r[2]!=None]
            sensitivity.append(dict(session=label,scale=alpha,events=len(items),
                    pre_old=sum(p[4] for p,n in items),preactive=sum(p[0]=='preactive' for p,n in items),
                    positive=len(seen),null=sum(n[0]=='seen' for p,n in items),
                    bracket5_ms=sum(p[1]<5*MS<=p[2] for p,n in items if p[0]=='seen'),
                    two_levels=sum(p[5] for p,n in items),p50_ns=float(np.median(seen)) if seen else None))
    write(dest,'时钟区间',bounds)
    write(dest,'比例变动',sensitivity)
    write(dest,'异常原包',exceptional)
    print('Supplementary',len(bounds),len(sensitivity),len(exceptional))

if __name__=='__main__':check(Path(sys.argv[1]))
