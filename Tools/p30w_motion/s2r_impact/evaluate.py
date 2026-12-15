"""Independent verification of graph, actions, sensor deliveries, poses and clearances."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import sys,math
import numpy as np
from s2r_visibility import audit,scoring
from s2r_mission.branch import csv_out
from s2r_reserve.review import pixels
from . import run,transfer,spacing,score,near
from .run import e,require,sha,sim

def physical(q,arm,s,c,z,body,log,ob,h,scan):
    t=c['at']; k=t//20
    require(log['start']==t and score.check_trace(t,q,z['plant']) and
        np.allclose(log['origin'][:2],q[0,:2],rtol=0,atol=1e-10),'fixed clock '+s['id'])
    visible,zone,expanded,gap,fw,lat=spacing.inspect(c,q)
    slots=np.arange(k,k+260)
    permit=ob[slots,17].astype(int)
    blocked=ob[slots,7].astype(int)
    events=score.episodes(zone[:-1],permit,blocked)
    require(not ob[:k,7].any(),'prior halt')
    raw=(zone if arm=='prior' else expanded)[:-1:40]
    if arm=='sector':raw=(zone | (expanded & (np.round(fw,2)>=.64)))[:-1:40]
    require((scan[slots[raw],2]==0).all(),'raw measurement')
    if c['target']:require(len(events)>=2 and events[-1]['start']>=c['start']+2540,'missing return')
    stops=np.flatnonzero(blocked)
    i=k+int(stops[0]) if len(stops) else None
    resets=log['restarts']
    j=resets[0][1]//20 if resets else len(ob)
    req=z['requested'];cmd=z['command'];zero=stable=None
    if i is not None:
        require(not req[i:j].any() and not ob[i:j,17].any() and
            (not events or 20*(j-k)>=events[-1]['end']),'motion during hold')
        zz=np.flatnonzero(~cmd[i:j].any(axis=1))
        if len(zz):zero=20*(i+int(zz[0]))
        v=scoring.stable_index(h['peak_xy'][160:],h['peak_spin'][160:],i,j)
        if v is not None:stable=20*v
    first=events[0]['start'] if events else None
    fine=lambda x: int(x*2) if x is not None else None
    timely=sum(r['overlap'] for r in events)
    coarse=int(permit[zone[:-1:40]].sum()*20)
    app=c['start'] if visible.any() else None
    deny=20*(i-k) if i is not None else None
    def stat(u):
        if u is None:return None,None
        p=fine(u);w=q[p:p+4001]
        require(len(w)==4001,'stop interval')
        return 1000*float(np.linalg.norm(w[:,:2]-w[0,:2],axis=1).max()),1000*float(spacing.travel(w).max())
    cen,edge=stat(first)
    post,extent=stat(deny)
    delay=deny-first if deny is not None and first is not None else None
    cause='none' if i is None else ('both' if ob[i,11] and not ob[i,10] else
          'depth' if not ob[i,10] else 'tip' if ob[i,12] else 'rgb')
    tick=np.where(zone[:-1:40])[0]
    nominal=int(20*tick[0]) if len(tick) else None
    speed=np.linalg.norm(body[slots,7:9],axis=1)
    approach=None if first is None else int(first//20)
    def at(first):return None if first is None else first+t
    first_sensor=next((l for l in slots if not scan[l,5]),None)
    first_rgb=next((l for l in slots if ob[l,11]),None)
    peak_tilt=np.degrees(np.arccos(np.clip(1-2*(q[:,4]**2+q[:,5]**2),-1,1)))
    data=dict(start_ms=t,appearance_ms=at(app),entry_ms=at(first),tick_entry_ms=at(nominal),
        range_ms=None if first_sensor is None else int(first_sensor*20),
        rgb_ms=None if first_rgb is None else int(first_rgb*20),cause=cause,
        deny_ms=at(deny),delay_ms=delay,zero_ms=zero,stable_ms=stable,
        after_deny_ms=None if stable is None else stable-20*i,
        overlap_ms=timely,coarse_ms=coarse,episodes=len(events),missed=sum(r['missed'] for r in events),
        last_ms=at(events[-1]['end']) if events else None,
        stopped=int(stable is not None),restarts=len(resets),resume_ms=20*j if resets else None,
        empty_stop=int(not events and i is not None),gap_mm=float(gap.min()*1000) if visible.any() else None,
        closest_ms=at(float(np.argmin(gap))*.5) if visible.any() else None,
        center_mm=cen,corner_mm=edge,post_mm=post,post_corner_mm=extent,
        speed_mps=None if approach is None else float(speed[approach]),
        request_mps=None if approach is None else float(np.linalg.norm(req[k+approach,:2])),
        tilt_deg=float(peak_tilt.max()),peak_torque=float(z['torques'][:,0].max()),
        over60=int(z['torques'][:,2].sum()),second_ms=at(events[1]['start']) if len(events)>1 else None)
    rows=[dict(t=int(l*20),elapsed_ms=int(20*n),target=int(visible[40*n]),occupied=int(zone[40*n]),
         overlap_ms=.5*int(zone[n*40:(n+1)*40].sum())*int(permit[n]),
         gap_mm=1000*float(gap[40*n]) if visible[40*n] else None,
         fw=float(fw[40*n]) if visible[40*n] else None,lat=float(lat[40*n]) if visible[40*n] else None,
         raw=int(scan[l,2]),clear=int(scan[l,5]),frame=int(ob[l,15]),rgb=int(ob[l,11]),
         permit=int(permit[n]),request=float(np.linalg.norm(req[l,:2])),cmd=float(np.linalg.norm(cmd[l,:2])),
         speed=float(speed[n]),yaw_rate=float(body[l,12]),tilt=float(peak_tilt[n*40])) for n,l in enumerate(slots)]
    return data,rows

def one(args):
    root,plan,model,s,k,a,version=args
    path=root/k/a
    c=near.config(plan,s,k)
    params=dict(plan,scenario={s:c})
    adj=sim.gc.variant.adjust
    cap=dict(prior=None,wide=None,slow=.1,mid=.15,creep=.06,sector=.10)[a]
    def expected(mode,pose,goal,h,start,cmd):
        order=adj(mode,pose,goal,h,start,cmd)
        if cap and list(start)==[1.2,4.] and math.dist(pose[:2],start)<=.400000000001:
            v=math.hypot(order[0],order[1])
            if v>cap:order=[order[0]*(cap/v),order[1]*(cap/v),order[2]]
        return order
    f=path/(s+'-body.npz')
    with np.load(f) as data:q=data['q']
    with patch.object(audit,'physical',lambda *args:physical(q,a,*args)),patch.object(
         audit,'pixels',lambda f,t,g,_:pixels(f,t,g,False)),patch.object(sim.gc.variant,'adjust',expected):
        rows,acks,photos,ticks=audit.audit((path,params,model,s,'mask'))
    row,=rows
    group={'extra':'近距','sr9':'全程'}.get(version,'轮地/'+version)
    row.update(source=str(Path(group)/(path/row['source']).relative_to(root)),pose=sha(f),
               physics='sr9' if version=='extra' else version)
    if k=='sudden' and a=='prior':
        require(row['trace']==c['reference'],'prior')
    row['clean']=int(row['clean'] and not row['missed'] and
          (row['gap_mm'] is None or row['gap_mm']>0) and (not row['episodes'] or
           (row['stopped'] and row['restarts']==1)))
    for group in (rows,acks,photos,ticks):
        for item in group:item.update(version=version,arm=a,kind=k)
    return rows,acks,photos,ticks

def suite(base,out,n,versions):
    tasks=[]
    for version in versions:
        root=base/'全程' if version=='sr9' else base/'轮地'/version
        if version=='extra':root=base/'近距'
        plan,model={'sr9':run.design,'extra':near.design}.get(version,transfer.design)()
        require(e.receipts.read(root/'设计.json')==plan,'configuration')
        for (s,k,a),rec in zip(plan['jobs'],e.receipts.read(root/'回执.json'),strict=True):
            path=root/k/a
            require(rec['record']==e.receipts.receipt(path,s,'mask') and (s,k,a)==(rec['site'],rec['kind'],rec['arm'])
                   and rec['pose']==sha(path/(s+'-body.npz')),'trial')
            if version in ('m57','a54'):
                require(rec['profile']==version and rec['applied']==[[.005 if version=='m57' else .01]*5,
                         [.018]*4,[1.5]*4,3.,.003],'model')
            tasks.append((root,plan,model,s,k,a,version))
    require(len(tasks)==sum(dict(sr9=128,m57=32,a54=32,extra=64)[v] for v in versions),'job count')
    with ProcessPoolExecutor(n) as pool:data=list(pool.map(one,tasks))
    out.mkdir()
    for name,arr in zip(('任务','回执','点检','时序'),zip(*data),strict=True):
        rows=[row for items in arr for row in items]
        csv_out(out/(name+'.csv'),rows)
        print(name,len(rows))

if __name__=='__main__':suite(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),sys.argv[4:] or ['sr9','m57','a54','extra'])
