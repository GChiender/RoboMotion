"""Physical inspection. Crossing appearance and first occupancy can differ as the observer turns."""
import math
import numpy as np
from s2r_visibility.audit import scoring,ground_score,rooms,require

def first_tick(timeline,at):
    if not timeline or not at<=timeline[0]<at+1440 or not at+2540<=timeline[-1]<at+3980:
        raise ValueError('missing crossing')
    if any(x>=y for x,y in zip(timeline,timeline[1:])) or any(
       (x-at)%20 or 1440<=x-at<2540 for x in timeline):
        raise ValueError('clock')
    return timeline[0]

def physical(s,c,z,body,log,ob,h,scan):
    t=log['start']
    k=t//20
    L=len(ob)
    ox,oy,a=log['origin']
    require(np.allclose(body[k,:2],[ox,oy],rtol=0,atol=1e-10),'origin')
    seq=np.arange(k,k+231)
    stamp=20*seq
    local=stamp-t-c['start']
    b=np.where(local<2540,(local-720)/1000,(3260-local)/1000)*c['side']
    present=(((local>=0)&(local<1440))|((local>=2540)&(local<3980)))&c['target']
    x=ox+c['distance']*math.cos(a)-b*math.sin(a)
    y=oy+c['distance']*math.sin(a)+b*math.cos(a)
    dx=x-body[seq,0];dy=y-body[seq,1];yaw=ground_score.yaw(body[seq])
    fw=np.round(dx*np.cos(yaw)+dy*np.sin(yaw),2)
    lat=np.round(dy*np.cos(yaw)-dx*np.sin(yaw),2)
    zone=present&(fw>=-.40)&(fw<=1.90)&(np.abs(lat)<=.84)
    require(np.all(scan[seq[zone],2]==0),'unobserved raw zone')
    appearance=t+c['start']
    first=first_tick(stamp[zone].tolist(),appearance)//20 if c['target'] else appearance//20
    marker=appearance//20
    clear=min((rooms.gen.clearance(s,(u,v)) for u,v in zip(x[present],y[present])),default=None)
    overlap=int(ob[seq[zone],17].sum())
    block=np.flatnonzero(ob[k:,7])
    i=k+int(block[0]) if len(block) else None
    require(not c['target'] or i is not None,'missed detection')
    j=log['restarts'][0][1]//20 if log['restarts'] else L
    require(not c['target'] or j>seq[zone][-1],'premature release')
    cmd=z['command'];req=z['requested']
    yy=h['peak_xy'][160:];ww=h['peak_spin'][160:]
    zero=stopped=None
    if i is not None:
        require(not req[i:j].any() and not ob[i:j,17].any(),'veto')
        zeros=np.flatnonzero(~cmd[i:j].any(axis=1))
        zero=i+int(zeros[0]) if len(zeros) else None
        stopped=scoring.stable_index(yy,ww,i,j)
    def d(v):
        return None if v is None else int(20*(v-first))
    n=min(k+501,L)
    measured=[dict(t=20*l,t_rel=20*(l-first),occupied=int(l<=seq[-1] and zone[l-k]),
       observed=int(scan[l,5]),frame=int(ob[l,15]),block=int(ob[l,11]),permit=int(ob[l,17]),
       requested=float(np.linalg.norm(req[l])),command=float(np.linalg.norm(cmd[l])),
       speed=float(np.linalg.norm(body[l,7:9])),mm=float(1000*np.linalg.norm(body[l,:2]-body[first,:2]))) for l in range(k,n)]
    data=dict(start_ms=t,entry_ms=20*first if c['target'] else None,deny_ms=20*i if i is not None else None,
       delay_ms=d(i) if c['target'] else None,zero_ms=d(zero) if c['target'] else None,
       stable_ms=d(stopped) if c['target'] else None,overlap_ms=20*overlap,
       peak_mm=float(1000*np.max(np.linalg.norm(body[first:j+1,:2]-body[first,:2],axis=1))) if c['target'] else None,
       fixed_mm=float(1000*np.max(np.linalg.norm(body[first:first+101,:2]-body[first,:2],axis=1))) if c['target'] else None,
       center_m=float(np.hypot(dx[present],dy[present]).min()) if c['target'] else None,
       traversable_m=clear,restarts=len(log['restarts']),stopped=int(stopped is not None),
       empty_stop=int(not c['target'] and i is not None),resume_ms=20*j if j<L else None)
    data.update(appearance_ms=appearance if c['target'] else None,
        before_entry_ms=(first-marker)*20 if c['target'] else None,
        from_appearance_mm=float(1000*np.linalg.norm(body[marker:marker+101,:2]-body[marker,:2],axis=1).max()) if c['target'] else None,
        from_appearance_ms=(i-marker)*20 if c['target'] and i is not None else None)
    return data,measured

