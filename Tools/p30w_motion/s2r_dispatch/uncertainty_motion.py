"""Counterfactual decisions on frozen trajectories. Outputs never modify the original controller."""
import sys,math,json
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .uncertainty import inventory,archive,check,goal,world,offset,write,judge,angle,align,trailing

def monitor(p,gyro,n=25):
    slopes=np.diff(p[:,:2],axis=0)*50
    norm=lambda z:np.hypot(z[:,0],z[:,1])
    bound=np.maximum(norm(slopes[1:]),norm(1.5*slopes[1:]-.5*slopes[:-1]))+2*math.sqrt(2)*1.e-6/.02
    return trailing(np.r_[np.inf,np.inf,bound],n),trailing(abs(gyro)+.000005,n)

@lru_cache(1)
def proxy(src):
    rows=[json.loads(s) for s in (src/'本台图像时序01/full.jsonl').read_text().splitlines()]
    t0=rows[0]['ready_ns']
    return (np.array([r['ready_ns']-t0 for r in rows]),
            np.array([r['stamp_ns']-r['conversion_ns']-t0 for r in rows]),
            np.array([r['strict_links'] and not r['invalid'] for r in rows]))

def substitute(src,t):
    ready,stamp,valid=proxy(src)
    now=t*1000000
    k=align(ready,now)
    ref=stamp[k]//20000000
    ok=(now<=ready[-1])&(ref>=26)
    check(np.all((ref*20)<=t),'future read')
    individual=ok&valid[k]&(now-stamp[k]<=230000000)&np.r_[True,np.diff(k)==1]
    return ref.clip(0,len(t)-2),ok,individual

def controls(src,z,q,t,log):
    ob=z['observations']
    p=ob[:,2:5]
    spin=ob[:,5]
    v,w=monitor(p,spin)
    legacy=ob[:,6].astype(bool)
    check(np.array_equal(legacy[26:],((v<=.01)&(w<=.05))[26:]),'observer differs')
    # Final receipt retains measured distance, angle and stop, but lacks a full pose sample.
    raw=np.vstack((p,np.full((1,3),np.nan)))
    now=np.arange(len(t)); ok=now>=26
    native=np.r_[legacy,log['events'][-1]['stop']]
    yield 'logged',raw,native,ok,False
    vs,ws=monitor(p,spin,26)
    strict=np.r_[(vs<=.01)&(ws<=.05),False]
    observed=(now>=27)&(now<len(p))
    yield 'full26',raw,strict,observed,True
    # Simple unanimous second observation: no unavailable future rows or pose extrapolation.
    yield 'double',raw,native&np.r_[False,native[:-1]],ok,False
    for name,lag,bias in [('delay120',6,0),('plus',0,1),('minus',0,-1),('late_plus',6,1),('late_minus',6,-1)]:
        ix=(now-lag).clip(0)
        shifted=raw[ix]+bias*np.array([.04,-.03,math.radians(2.)])
        yield name,shifted,native[ix],(ix>=26)&(ix<len(p)),False
    anchors=z['anchors']; j=align(anchors[:,0],t)
    check(j.min()>=0 and np.all(anchors[j,0]<=t) and np.all(anchors[j,0]-anchors[j,1]==100),'anchors')
    anchored=p.copy()
    anchored[:,:2]=anchors[j[:-1],2:]
    av,aw=monitor(anchored,spin)
    yield 'coarse',np.vstack((anchored,np.full((1,3),np.nan))),np.r_[(av<=.01)&(aw<=.05),False],observed,False
    ix,valid,each=substitute(src,t)
    yield 'image_proxy',raw[ix],native[ix],valid,False
    yield 'image_single',raw[ix],native[ix]&each,valid,False

def conf(actual,est,m):
    return dict(n=int(m.sum()),observed_yes=int(sum((m&est).astype('i4'))) if len(m)<5 else int((m&est).sum()),
        valid=int((actual&m).sum()),false_yes=int((m&~actual&est).sum()),false_no=int((m&actual&~est).sum()))

def per_action(job):
    key,log,z=archive(job,('warm','plant','observations','anchors'))
    q,v,w=world(z);n=len(q);t=np.arange(n)*20
    ob=z['observations'];check(np.array_equal(ob[:,0],t[:-1]),'tick')
    tasks=log['tasks'];begins=[x for x in log['events'] if x['status']=='ACCEPTED']
    goals=np.array(list(map(goal,tasks)))
    start=np.array([r['ms']//20 for r in begins])
    ends=np.array([r['ms']//20 for r in log['replies']])
    check(len(start)==len(ends)==len(tasks) and ends[-1]==n-1 and np.min(ends-start)>=80,'unsupported')
    idx=np.arange(n);cursor=align(start,idx).clip(0)
    target=goals[cursor]
    active=(idx>=start[cursor]+25)&(idx<=ends[cursor])
    sample=active&(t%200==0)
    proposals=active&np.isin(idx,ends)
    check(proposals.sum()==len(tasks),'action boundaries')
    visit=np.array([row[3] for row in tasks])[cursor]
    stage=np.array(['return' if i==len(tasks)-1 else 'inspect' if r[3] else 'navigate' for i,r in enumerate(tasks)])
    anchor=z['anchors'];ak=align(anchor[:,0],t)
    anc_err=np.linalg.norm(anchor[ak,2:]-q[:,:2],axis=1)*1000
    a_stamp=anchor[ak,1].astype(int);available=a_stamp>=0
    anc_old=np.linalg.norm(anchor[ak[available],2:]-q[a_stamp[available]//20,:2],axis=1)*1000
    model=ob[:,2:5]
    e,h=offset(model,q[:-1])
    check(e.max()<1.e-6 and h.max()<.001,'odometry not recognized')
    prior=np.array([x['ms']//20 for x in log['checks']])
    check(len(prior)==3 and visit[prior].all(),'panel label')
    (brake,recover,since),=log['restarts']; j=recover//20
    hold=(t>=brake)&(t<=recover)
    clear=np.r_[(ob[:,10]>0)&(ob[:,11]==0),False]
    # Adjudicator alone sees q/v/w.
    d,a=offset(q,target)
    d26=trailing(d);a26=trailing(a);v26=trailing(v);w26=trailing(w)
    truth=judge(d26,a26,v26,w26)
    old=judge(*(trailing(x,25) for x in (d,a,v,w)))
    still=(v26<=.01)&(w26<=.05)
    vector=trailing(np.linalg.norm(z['plant'][:,10:13],axis=1))
    truth_only=dict(**key,observations=n-1,receipt_count=len(ends),old=int(old[ends].sum()),new=int(truth[ends].sum()),
        spin3_over=int((vector[ends-1]>.05).sum()),panel_ok=int(truth[prior].sum()),
        odom_max_mm=e.max()*1000,odom_angle_deg=h.max(),anchor_sample_mm=anc_old.max(),anchor_now_mm=anc_err.max(),
        anchor_peak_age_ms=max(t-a_stamp),first_still_ms=t[np.where(hold&still)[0][0]]-brake)
    # Window after the last true violation; compare 2 s of uninterrupted stationary clearance.
    release=(idx>=j-100)&(idx<=j)
    end=log['events'][-1];check(end['ms']==t[-1] and end['stop'],'final receipt')
    actions=[];metrics=[];recoveries=[];stops=[];examples=[]
    for variant,estimated,stop,known,span in controls(job[0],z,q,t,log):
        de,ae=offset(estimated,target)
        if variant in ('logged','double'):de[-1]=end['em'];ae[-1]=end['ed']
        if span:de=trailing(de);ae=trailing(ae)
        if variant=='logged':
            check(np.allclose(de[ends],[x['measured_m'] for x in log['replies']],atol=1e-9,rtol=0),'wrong target')
            check(np.allclose(ae[ends],[x['measured_deg'] for x in log['replies']],atol=1e-8,rtol=0),'wrong angle')
        yes=(de<=.08)&(ae<=5.)&stop
        check(np.isfinite(de[known]).all() and np.isfinite(ae[known]).all(),'missing estimate')
        for name,mask in [('steps',active),('regular200',sample),('in_motion',active&~still),
                          ('inspect',active&visit),('receipts',proposals),('return_receipts',proposals&(cursor==len(tasks)-1))]:
            metrics.append(dict(**key,variant=variant,group=name,missing=int((mask&~known).sum()),
                                **conf(truth,yes,mask&known)))
        for name,mask in [('whole',idx>=27),('hold',hold),('restart_2s',release)]:
            stops.append(dict(**key,variant=variant,group=name,missing=int((mask&~known).sum()),
                              **conf(still,stop,mask&known)))
        recoveries.append(dict(**key,variant=variant,hold_ms=brake,since_ms=since,recover_ms=recover,
             truth_2s=int(still[release].all()),estimated_2s=int(stop[release].all() and known[release].all()),
             clear_2s=int(clear[release].all()),speed_mm_s=max(v26[release])*1000,spin=max(w26[release]),
             early_still=int(np.sum(hold&known&stop&~still))))
        bad=(active&known&~truth&yes)
        for scope,flag in [('first',bad),('moving',bad&~still),('refused',proposals&known&truth&~yes)]:
            ix=np.flatnonzero(flag)
            if len(ix):
                k=ix[0]
                examples.append(dict(**key,variant=variant,example=scope,index=cursor[k],ms=t[k],
                    truth_mm=d26[k]*1000,truth_deg=a26[k],speed_mm_s=v26[k]*1000,spin=w26[k],
                    estimated_mm=de[k]*1000,estimated_deg=ae[k],estimated_stop=int(stop[k])))
        for i,(b,k) in enumerate(zip(start,ends)):
            win=slice(b+25,k+1)
            def first(flags):
                q=np.flatnonzero(flags[win]);return t[b+25+q[0]] if len(q) else None
            actions.append(dict(**key,index=i,stage=stage[i],variant=variant,ms=t[k],known=int(known[k]),
              old25=int(old[k]),truth=int(truth[k]),truth_mm=d26[k]*1000,truth_deg=a26[k],
              speed_mm_s=v26[k]*1000,spin=w26[k],span3=vector[k-1],est_mm=de[k]*1000 if known[k] else None,
              est_deg=ae[k] if known[k] else None,est_stop=int(stop[k]) if known[k] else None,
              accept=int(yes[k]) if known[k] else None,first_true_ms=first(truth),first_est_ms=first(known&yes),
              false_ticks=int(bad[win].sum()),decision_ms=int(np.sum(known[win]&yes[win]))*20))
    return [truth_only],actions,metrics,recoveries,stops,examples

def run(dest):
    jobs=inventory(dest)
    files=['原轨迹','动作逐项','判定分组','暂停恢复','停稳分组','反例']
    records=[[] for _ in files]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for j,row in enumerate(pool.map(per_action,jobs)):
            for col,x in zip(records,row):col.extend(x)
            if j%20==19:print(j+1,list(map(len,records)),flush=True)
    for name,table in zip(files,records):write(dest/(name+'.csv'),table)
if __name__=='__main__':run(Path(sys.argv[1]))
