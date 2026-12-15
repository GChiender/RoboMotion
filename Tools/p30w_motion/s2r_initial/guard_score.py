"""Read-only causal pair audit using solver trajectories and immutable intervention records."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import sys,csv,json,math
import numpy as np

ROOT=Path(__file__).resolve().parents[3]


def need(ok,label):
    if not ok:raise ValueError(label)


def digest(file):return sha256(file.read_bytes()).hexdigest()
def read(file):return json.loads(file.read_text())


def still(q):
    need(q.shape[1]>=13 and np.isfinite(q).all(),'bad state')
    flags=(np.hypot(q[:,7],q[:,8])<=.01)&(np.abs(q[:,12])<=.05)
    out=np.zeros(len(q),dtype=bool)
    if len(q)>=25:out[24:]=np.convolve(flags.astype(int),np.ones(25,dtype=int),mode='valid')==25
    return out


def permit(s,i):
    return bool(100<=i<len(s) and s[i-100:i+1].all())


def excited(kind,v,w):
    if kind=='arc':return bool(v>.135 and abs(w)>.20)
    if kind=='straight':return bool(v>.135)
    return bool(abs(w)>.35)


def prefix(a,b):
    length=min(len(a['mit']),len(b['mit']))
    delta=b['mit'][:length]-a['mit'][:length]
    when=np.flatnonzero((delta!=0.).any(axis=(1,2)))
    i=int(when[0]) if len(when) else None
    for key in ('plant','command','warm','observations'):
        if key not in a:continue
        n=None if key=='warm' or i is None else i+int(key!='plant')
        need(np.array_equal(a[key][:n],b[key][:n]),'pre-intervention state '+key)
    if i is not None:
        need(np.all(delta[i,-4:,4]==-4) and np.count_nonzero(delta[i])==4,'not 12 -> 8')
        need(i>0 and np.max(abs(a['command'][i-1]))>1e-10 and np.max(abs(a['command'][i]))<=1e-10,
             'not the first zero after activity')
    return i


def one(data,job,group):
    folder=data[0]
    result=data[1]
    track=folder/job['name']
    for name,key in [('trace.npz','npz'),('review.json','decision'),('stimulus.json','stimulus')]:
        need(digest(track/name)==result[key],'raw hash mismatch')
    d=read(track/'review.json');stim=read(track/'stimulus.json');w=stim['world']
    need(d['name']==job['name']==result['name'],'run name')
    with np.load(track/'trace.npz',allow_pickle=False) as pack:
        z={name:pack[name] for name in ['plant','warm','mit','command','requested','observations','torques','pairs']}
    ob=z['observations'];n=len(ob);a=np.asarray(stim['inputs'])
    need(len(z['plant'])==n and len(z['warm'])==160 and len(a) in (n,n+1),'time base')
    a=a[:n]  # A REVIEW can consume a final observation without another physics step.
    need(np.array_equal(ob[:,0],np.arange(n)*20) and np.array_equal(a[:,0],ob[:,0]),'clock')
    need(abs(w['total_kg']-57.2697625-job['load'])<1.e-5 and w['wheel_cap']==[60.]*4,'load or actuator cap')
    lag=job['model']=='fit1'
    need(w['delay_ticks'][-4:]==[11*int(lag)]*4 and
         w['wheel_damping']==[.05 if lag else 1.]*4 and w['floor_mu']==(.15 if job['band'] else 1.),'plant')
    need(abs(w['floor_normal'][0]+math.sin(math.radians(job['slope'])))<1.e-8,'plane angle')
    qfull=np.vstack((z['warm'],z['plant'][:,:13]))
    q=qfull[159:]
    truth=still(qfull)[159:]
    force=np.any(a[:,1:7]!=0.,axis=1)
    goal=job['start']//20
    visible=bool(d['start'] is not None)
    need(not visible or d['start']==job['start'],'unexpected stimulus time')
    if visible:
        need(math.dist(q[goal,:2],d['origin'][:2])<1.e-8,'trigger position')
    active=np.max(abs(z['command']),axis=1)>1.e-10
    onset=np.flatnonzero(np.r_[False,active[:-1]]&~active)
    kd=z['mit'][:,-4:,4]
    for u in onset:
        need(np.all(kd[u]==(8 if job['brake']=='ramp8' else 12)),'bad first hold')
        if u+1<n and not active[u+1]:need(np.all(kd[u+1]==12),'missing second hold')
    need(not z['requested'][ob[:,17]==0].any(),'unpermitted demand')
    need(not np.any((ob[:,17]>0)&((ob[:,18]>0)|(ob[:,7]>0)|(ob[:,10]==0)|(ob[:,11]>0)|(ob[:,19]==0))),
         'bypassed safety veto')
    need(not d['checks'] and not d['replies'],'trial unexpectedly crossed first checkpoint')
    point=np.arange(n)-goal
    clear=(ob[:,10]>0)&(ob[:,11]==0)&(ob[:,18]==0)&(ob[:,19]>0)
    clear&=~((point>=0)&(point<110))
    measured=ob[:,6]>0
    restarted=[]
    for blocked,t,since in d['restarts']:
        i=t//20
        valid=permit(clear&truth[:n],i) and permit(clear&measured,i)
        restarted.append(dict(run=job['name'],block_ms=blocked,resume_ms=t,since_ms=since,
           hard_clear_ms=t-(job['start']+2200),valid=int(valid),
           peak_mm_s=float(1000*np.max(np.hypot(q[i-124:i+1,7],q[i-124:i+1,8]))),
           peak_rad_s=float(np.max(abs(q[i-124:i+1,12])))))
    start=goal
    end=min(n,goal+60)
    j=restarted[0]['resume_ms']//20 if restarted else n
    true_ticks=np.flatnonzero(truth[start:j+1])
    sensed=np.flatnonzero(measured[start:j])
    first=int(true_ticks[0]) if len(true_ticks) else None
    stop=first*20 if first is not None and visible else None
    v=math.hypot(*q[start,7:9]) if visible else None
    rot=float(q[start,12]) if visible else None
    fired=bool(visible and excited(job['kind'],v,rot) and np.any(active[:start]))
    event_zero=next((int(x) for x in onset if x>=start),None)
    # Include 101 scheduler samples spanning a full 2 s and the 25-sample true window at each.
    unsafe=sum(1-r['valid'] for r in restarted)
    indices=np.flatnonzero((ob[:,17]>0)&np.r_[True,ob[:-1,17]==0])
    bad_enable=sum(not permit(truth[:n]&clear,i) for i in indices if i>start and
                   np.any(ob[start:i,7]>0))
    t=z['torques']
    after=z['torques'][start:end,:] if visible else np.empty((0,3))
    has=bool(visible and len(after))
    full=bool(has and end==start+60)
    masked=truth[:n]&clear
    enough=np.flatnonzero(np.convolve(masked.astype(int),np.ones(101,dtype=int),'valid')==101)+100 if n>=101 else []
    opportunities=[int(i) for i in enough if goal+110<=i<=j and i%10==0]
    gap=None;turn=None
    if visible and first is not None:
        span=q[start:start+first+1]
        delta=span[:,:2]-q[start,:2]
        gap=float(np.linalg.norm(delta,axis=1).max()*1000.)
        w0,x0,y0,z0=span[:,3:7].T
        h=np.unwrap(np.arctan2(2*(w0*z0+x0*y0),1.-2*(y0*y0+z0*z0)))
        turn=float(np.degrees(np.abs(h-h[0]).max()))
    fault=job['case'] in ('pair_loss','gpt')
    fault_at=next((i for i in range(n) if ob[i,18]>0),None)
    qualified_refusal=bool(fired and not restarted and opportunities and not fault)
    loss=0
    if visible and first is not None:
        streak=truth[goal+first:j+1]
        loss=int(np.sum(streak[:-1]&~streak[1:]))
    key=dict(group=group,sid=job['scene']['id'],model=job['model'],kind=job['kind'],case=job['case'])
    row=dict(**key,run=job['name'],brake=job['brake'],grade=job['slope'],kg=job['load'],
          heading=job['heading'],band=int(job['band']),status=d['reason'],triggered=int(visible),
          first_ms=job['start'],duration_ms=n*20,excited=int(fired),moving=int(active[:start].any()),
          entry_m_s=v,entry_rad_s=rot,first_zero_ms=None if event_zero is None else (event_zero-goal)*20,
          full=int(full),true_stop_ms=stop,measured_stop_ms=int(sensed[0]*20) if len(sensed) else None,
          max_mm=gap,turn_deg=turn,lost=loss,
          sensed_false_ticks=int(np.sum(measured[start:j]&~truth[start:j])),
          missed_ticks=int(np.sum(~measured[start:j]&truth[start:j])),
          bad_resume=int(unsafe),unauthorized_enable=int(bad_enable),resumed=len(restarted),
          resume_ms=None if not restarted else (j-goal)*20,
          fault=int(fault),trip_ms=None if fault_at is None else fault_at*20,
          after_fault_requests=0 if fault_at is None else int(np.any(z['requested'][fault_at:])),
          opportunity=int(bool(opportunities)),unserved=int(qualified_refusal),
          force_samples=int(force.sum()),peak_nm=float(after[:,0].max()) if has else None,
          brake_nm=float(after[:,1].max()) if has else None,
          over60=int(after[:,2].sum()) if has else None,
          all_peak=float(t[:,0].max()),all_over=int(t[:,2].sum()),
          collision=int(bool(d['hit'])),issue=d['issue'],urgent=int(d['unqualified']),
          max_load_N=float(np.max(np.abs(a[:,1:4]))) if n else 0,
          body_total_kg=w['total_kg'],npz_hash=result['npz'])
    return row,restarted,z,d,stim


def pair(args):
    folder,group,u,v,a,b=args
    first=one((folder,a),u,group)
    second=one((folder,b),v,group)
    i=prefix(first[2],second[2])
    x=first[0];y=second[0]
    need(first[3]['origin']==second[3]['origin'] and first[4]['world']==second[4]['world'],'mismatched trigger')
    n=min(len(d[4]['inputs']) for d in (first,second))
    need(first[4]['inputs'][:n]==second[4]['inputs'][:n],'stimulus discrepancy')
    need(x['excited']==y['excited'],'pair activation')
    if x['excited']:need(i is not None and i*20>=x['first_ms'],'unqualified')
    base={k:x[k] for k in ('group','sid','model','kind','case','grade','kg','heading','entry_m_s','entry_rad_s',
                             'excited','fault','triggered','moving','first_ms')}
    metrics=['true_stop_ms','max_mm','turn_deg','resume_ms','resumed','lost','peak_nm','brake_nm','over60',
             'all_peak','all_over','bad_resume','unserved','sensed_false_ticks','missed_ticks']
    both=bool(x['excited'] and x['full'] and y['full'] and not x['fault'])
    comparison=dict(**base,first_change_ms=None if i is None else i*20,
             eligible=int(both),old_status=x['status'],new_status=y['status'])
    for metric in metrics:
        comparison['old_'+metric]=x[metric]
        comparison['new_'+metric]=y[metric]
        comparison['delta_'+metric]=None if x[metric] is None or y[metric] is None else y[metric]-x[metric]
    return [x,y],comparison,first[1]+second[1]


def content(root,workers):
    jobs=[]
    for group,sub in [('primary',''),('explore','复合')]:
        folder=root/sub
        plan=read(folder/'design.json')
        for k,h in plan['sources'].items():need(digest(ROOT/k)==h,k)
        results=read(folder/'results.json')
        for i in range(0,len(results),2):
            u,v=plan['jobs'][i:i+2]
            need(u['brake']=='flat12' and v['brake']=='ramp8','pair')
            jobs.append((folder,group,u,v,results[i],results[i+1]))
    need(len(jobs)==176,'selection')
    with ProcessPoolExecutor(max_workers=workers) as pool:data=list(pool.map(pair,jobs,chunksize=2))
    rows=[v for trials,_,_ in data for v in trials]
    pairs=[p for _,p,_ in data]
    resume=[r for _,_,releases in data for r in releases]
    return {'逐次.csv':rows,'成对.csv':pairs,'恢复.csv':resume}


def main():
    dest=Path(sys.argv[1]);workers=int(sys.argv[2])
    need(1<=workers<=6,'workers')
    files=content(dest,workers)
    for key,rows in files.items():
        if sys.argv[3]=='write':
            with (dest/key).open('x',encoding='utf-8-sig',newline='') as file:
                csvwriter=csv.DictWriter(file,fieldnames=list(rows[0]))
                csvwriter.writeheader();csvwriter.writerows(rows)
        else:
            with (dest/key).open(encoding='utf-8-sig',newline='') as file:
                expected=[{k:str(v) if v is not None else '' for k,v in r.items()} for r in rows]
                need(expected==list(csv.DictReader(file)),key+' readback')
        print(sys.argv[3],key,len(rows))


if __name__=='__main__':main()
