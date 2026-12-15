"""Separate IRL wheel spin from leg closure and compare to SR9; no correction applied."""
from pathlib import Path
import csv,json
import numpy as np
from .ground_raw import TASK,NAMES,MS,require,sha

def kinematic(s,offset):
    order=np.array([list(s['order']).index(n) for n in NAMES])
    cols=offset+order+16*(np.arange(16)%4==3)
    return s['states'][:,cols]

def alternative(jt,p,q,a,b,leg,params):
    """Wheel-position differences only for unclipped axes."""
    i=jt.searchsorted(a,'right')-1
    j=jt.searchsorted(b)+1
    t=jt[i:j]-a;u=q[i:j,3::4]
    if np.max(abs(u))>=12.49 or np.max(abs(np.diff(u,axis=0)))>1.:return {}
    knots=np.r_[0,t[1:-1],b-a]
    x=np.array([np.interp(knots,t,v) for v in u.T]).T
    data=p[i:j].copy()
    data[[0,-1]]=np.array([np.interp([0,b-a],t,v) for v in data.T]).T
    pts,_,_=leg.patch(data,params)
    v=np.zeros((len(x)-1,4,2))
    v[:,:,0]=-np.diff(x,axis=0)*params[-1]
    spin_q=np.degrees(leg.invert(pts,v).sum())
    return dict(spin_q=spin_q,wheel_change_rad=np.max(abs(x[-1]-x[0])))

def patrol(leg,params,rotation):
    root=TASK.parents[1]/'task_p30w_s2r_refuge/main'
    table=root/'核验/任务.csv'
    require(sha(table)=='7f11ae7f22797c0f592b8b29883e8c372fea757c3a666f94a7bb0039e6765d4a','task')
    with table.open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    out=[]
    for row in rows:
        if row['kind']!='direct_clear' or row['site'] not in ('R519','R528'):continue
        path=root/row['source']
        require(sha(path)==row['trace'],'trace')
        doc=json.loads(path.with_name('review.json').read_text())
        geom=doc['geometry'][-1]
        goal=geom['goal'][2]
        with np.load(path) as z:
            body=z['plant']
            # plant[k] is the result of the command sent at k*20 ms.
            t=(np.arange(len(body))+1)*20*MS
            u=z['command']
            q=kinematic(dict(states=body,order=z['axis']),13)
        last=np.flatnonzero(np.any(u!=0,1))[-1]
        w,x,y,d=body[:,3:7].T
        yaw=np.arctan2(2*(w*d+x*y),1-2*(y*y+d*d))
        err=np.degrees(np.arctan2(np.sin(yaw-goal),np.cos(yaw-goal)))
        first=next(x['ms'] for x in doc['events'] if x['local_fault'])
        at=t[last];gtime=geom['ms']*MS
        for label,a,b in [('early',at,at+500*MS),('until_geometry',at+500*MS,gtime),('inspection',gtime,first*MS),
                          ('final',at,t[-1])]:
            if b<=a:continue
            v=leg.solve(t,q,params,a,b)
            delta=rotation(t,body[:,[4,5,6,3]],a,b)
            ea,eb=err[t.searchsorted([a,b])]
            require(abs(delta-(eb-ea))<1e-8,'pose')
            out.append(dict(site=row['site'],segment=label,from_ms=a//MS,to_ms=b//MS,
                start_deg=ea,end_deg=eb,delta_deg=delta,kin=v['yaw'],legs=v['leg'],wheels=v['spin'],
                residual=delta-v['yaw'],mismatch_mm=v['max_mis_mm'],source=row['trace'],
                review=sha(path.with_name('review.json'))))
    require(len(out)==7,'missing patrol')
    return out

def bias(raw):
    t=raw['send_ns']
    mask=((t-t[0])>20000*MS)&((t-t[0])<445000*MS)
    out=[]
    for i in range(3,16,4):
        q=raw['q'][mask,i]
        dq=raw['dq'][mask,i]
        u,count=np.unique(dq,return_counts=True)
        j=count.argmax()
        out.append(dict(axis=NAMES[i],count=len(q),modal=u[j],fraction=count[j]/len(q),
                        mean=dq.mean(),position_range=np.ptp(q),position_diff=q[-1]-q[0]))
    return out
