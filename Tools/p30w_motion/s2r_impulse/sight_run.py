"""Independent clock integrals and clock falsification on frozen C / D optical rates."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,sys
import numpy as np
from s2r_driveclock.rollout import records,extract,forecast,ref,real,STEP,output,require
from .sight_risk import bands,components,robustness
from .sight import read,detail,summarize,intervals,angle,EVENTS,PINS,CAMS,MS,SHIFTS,OPTIC,MOTION,REFERENCE

LAGS=(0,2,5.5)
PHASES=('all','start','cruise','stop')

def worker(job):
    case,lag=job
    if case is None:
        r,a,_=ref.source('D12')
        key='D1'
        clips=list(EVENTS)[2:]
    else:
        key,_,_,r,a,*_=case
        clips=[key]
    z,prev,n=forecast(key,r,a,lag)
    history=z['history']
    t=a['t'][0]+np.arange(len(history),dtype=np.int64)*STEP
    digest=real.fingerprint(history)
    targets=real.fingerprint(z['mit'])
    out={}
    for k in clips:
        base,=(row for row in read(MOTION) if row['clip']==k and float(row['lag'])==lag)
        require(digest==base['state_sha'] and targets==base['mit_sha'] and prev==int(base['seed_ns'])<t[0] and n==int(base['changed_intervals']),'baseline reproduction')
        out[k]=bands(k,detail(k,t,history[:,7:10]),t,history[:,7:10])
    print('trace',key,lag,digest[:12],flush=True)
    return lag,out,dict(clip=key,lag=lag,state=digest,targets=targets,start=int(t[0]),previous=prev)

def matched(k,r):
    ti=r['raw_imu_send_ns']
    gyro=r['raw_imu'][:,3:6]
    obs=detail(k,ti,gyro)
    a,b,t,w=intervals(k,obs,ti,gyro)
    recorded=np.array([m['prior_gyro'] for m in obs])
    unshifted=np.array([m['estimate'] for m in obs])
    np.testing.assert_allclose(unshifted,recorded,atol=1.e-10,rtol=0)
    peer_a,peer_b=np.array([[m['peer_begin'],m['peer_end']] for m in obs],dtype=np.int64).T
    waits=np.array([[m['wait_prev_ms'],m['board_wait_ms']] for m in obs])
    require(np.isfinite(waits).all() and np.min(waits)>0,'dequeue')
    def average(x,y):return angle(t,w,x,y)*1.e9/(b-a)[:,None]
    plus=REFERENCE*MS
    estimates={d:average(a+d*MS,b+d*MS) for d in (*SHIFTS,111)}
    estimates.update(
        peer=average(peer_a+plus,peer_b+plus),
        shared=average((a+peer_a)//2+plus,(b+peer_b)//2+plus),
        dequeue=average(a+np.rint(waits[:,0]*MS).astype(np.int64),b+np.rint(waits[:,1]*MS).astype(np.int64)))
    np.testing.assert_array_equal(estimates[REFERENCE],unshifted)
    return obs,estimates

def score(rows,observed,model):
    identities=np.array([r['clip'] for r in rows])
    stages=np.array([r['phase'] for r in rows])
    cams=np.array([r['camera'] for r in rows])
    def groups():
        for k in ('C','D',*EVENTS):
            filt=identities==k if k in EVENTS else np.array([EVENTS[r].startswith(k) for r in identities])
            for cam in ('both',*CAMS):
                for p in PHASES:
                    use=filt&(True if cam=='both' else cams==cam)&(True if p=='all' else stages==p)
                    require(use.any(),'empty condition')
                    yield k,cam,p,use
    scans=[];controls=[];scores=[];reg=[]
    fit={}
    for k,cam,p,use in groups():
        if k not in ('C','D') and cam=='both':continue
        if p!='all' and k not in ('C','D') and cam!='both':continue
        stats=[]
        for d in SHIFTS:
            entry=summarize(k,cam,observed[use],model[d][use])
            stats.append(entry)
            scans.append(dict(**entry,phase=p,ms=d))
        best=min(range(len(SHIFTS)),key=lambda i:(stats[i]['xyz_rmse'],abs(SHIFTS[i]-REFERENCE)))
        band=[SHIFTS[i] for i,g in enumerate(stats) if g['xyz_rmse']<=1.05*stats[best]['xyz_rmse']]
        fit[k,cam,p]=dict(**stats[best],ms=SHIFTS[best],phase=p,lo=min(band),hi=max(band),band_size=len(band))
    for k,cam,p,use in groups():
        for name in ('imu','sim0','sim2','sim5.5'):
            source=model[REFERENCE] if name=='imu' else model[name]
            entry=summarize(k,cam,observed[use],source[use])
            scores.append(dict(**entry,phase=p,source=name))
            if name!='imu':
                pair=summarize(k,cam,model[REFERENCE][use],source[use])
                reg.append(dict(**pair,phase=p,source=name))
        if k in ('C','D') and p=='all':
            other='D' if k=='C' else 'C'
            for label,d in [(str(d),d) for d in (0,11,-9,31,111,'dequeue','shared','peer')]+[('transfer',fit[other,cam,'all']['ms'])]:
                score=summarize(k,cam,observed[use],model[d][use])
                controls.append(dict(**score,reference=label,argument=d))
    return scans,list(fit.values()),controls,scores,reg

def export(src,images,stats,folder,simulations):
    obs=np.array([r['rate'] for r in src])
    require(all(x.shape==obs.shape and np.isfinite(x).all() for x in images.values()),'shape')
    scans,fit,controls,scores,reg=score(src,obs,images)
    details=[]
    for i,r in enumerate(src):
        row={name:r[name] for name in ('clip','camera','phase')}
        row.update(event=EVENTS[r['clip']],start_seq=r['seq']-1,end_seq=r['seq'],begin_ns=r['begin'],end_ns=r['end'],
                   dequeue_a=r['wait_prev_ms'],dequeue_b=r['board_wait_ms'],end_skew_ms=(r['end']-r['peer_end'])/MS)
        for key,x in [('image',obs),('gyro',images[11])]+[(s,images[s]) for s in ('sim0','sim2','sim5.5')]:
            row.update({key+'_'+axis:float(item) for axis,item in zip('xyz',x[i],strict=True)})
        details.append(row)
    excluded=[dict(event=r['event'],seq=r['end_seq'],reason=r['status']) for r in read(OPTIC)
              if r['event'] in set(EVENTS.values()) and r['status']!='ok']
    active=components(src,images)
    alternate=robustness(src,images,simulations)
    folder.mkdir(exist_ok=False)
    output(folder,'分项',active[0])
    output(folder,'误差构成',active[1])
    output(folder,'偏移复算',alternate)
    for name,cells in [('同帧',details),('剔除',excluded),('轨迹',stats),('时差扫描',scans),('时差最优',fit),
                       ('对照',controls),('影像误差',scores),('陀螺误差',reg)]:
        output(folder,name,cells)
    roster=lambda r:r['clip'] in ('C','D') and r['camera']=='both' and r['phase']=='all'
    result=dict(independent_session=False,trained=False,hardware=False,rows=len(details),
                intervals=dict(Counter(d['clip'] for d in details)),clock_ms=11,units='rad/s',
                shift=[r for r in fit if roster(r)],measurements=[r for r in scores if roster(r)],
                inputs={str(p.relative_to(p.parents[4])):v for p,v in PINS.items()})
    (folder/'摘要.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print('PASS',len(src),len(scores),len(stats),flush=True)

def main(folder):
    jobs,_=records()
    cases=[extract(*j) for j in jobs[-2:]]
    require(tuple(q[0] for q in cases)==tuple(EVENTS)[:2],'C cases')
    src=[];items=[];finger=[]
    rd=ref.source('D12')[0]
    for i,k in enumerate(EVENTS):
        rows,estimates=matched(k,rd if k.startswith('D') else cases[i][3])
        src+=rows
        items.append(estimates)
    images={d:np.vstack([item[d] for item in items]) for d in items[0]}
    with ProcessPoolExecutor(3) as pool:
        jobs=pool.map(worker,[(case,d) for case in (None,*cases) for d in LAGS])
        groups={lag:{} for lag in LAGS}
        for lag,vals,history in jobs:
            groups[lag].update(vals)
            finger.append(history)
    simulations={}
    for lag,group in groups.items():
        require(set(group)==set(EVENTS),'missing prediction')
        key='sim'+str(lag)
        simulations[key]={d:np.vstack([group[k][d] for k in EVENTS]) for d in range(6,16)}
        images[key]=simulations[key][11]
    export(src,images,finger,folder,simulations)

if __name__=='__main__':main(Path(sys.argv[1]))
