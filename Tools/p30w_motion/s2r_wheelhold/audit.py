"""Match raw station photos and task graph permissions; optionally regrade all sensor streams."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import numpy as np
from s2r_station.evidence import matrix,check_stop
from .patrol import HERE,OLD,design,jobs,SCHEDULE,FIX,DYNAMIC,run,require,load,sha
from .roll import real

def grade(job):
    base,arm,s,mode=job
    source=base/arm/s
    d,branch,old,ref=design(arm,s)
    if mode=='check':
        with TemporaryDirectory() as tmp:
            check=Path(tmp)
            run.assess(source/run.G,check,1,d)
            for name in ('单穿.json','单穿.csv','单穿签收.csv'):
                require(sha(check/name)==sha(source/'核验'/name),'regrade')
    item=matrix(source,d)[s]
    decision,events=check_stop(source,s,item,'ok',branch)
    r,v,p,rgb,entry,folder=item
    previous=load(OLD/'main'/'全图签收'/(s+'.json'))
    require(all(old[k]==r[k] for k in ('batch','site','kind','provider','name','fixture','route','steps')) and
        int(old['qualified'])==1 and old['trace']==previous['trace'] and previous['passed']==1,'pair context')
    if arm=='SR9':
        require(r==old and all(entry[k]==val for k,val in ref.items()) and
            events==previous['checks'] and decision['digest']==previous['digest'],'SR9 duplicate')
    grip=entry['friction']
    t=int(r['end_ms'])
    require(grip['steps']==(t//20+160)*40 and grip['arm']==arm and t%20==0,'step clock')
    if arm=='SR9':require(grip['checks']==grip['peak_Nm']==0,'control')
    else:require(0<grip['peak_Nm']<=.750000001 and grip['checks']==(grip['steps']+30)//31,'dry friction')
    with np.load(p) as f:
        z=f['plant']
        speed=np.hypot(z[:,7],z[:,8])
        count=len(speed)
        require(len(f['requested'])==count and count==len(f['command']) and
            np.isfinite(z).all() and np.isfinite(f['command']).all(),'plant')
        quiet=0
        if r['review_ms']:
            j=int(r['review_ms'])//20
            require(not f['observations'][j:,17].any() and not f['command'][j:].any()
                    and not f['requested'][j:].any(),'post review control')
            quiet=count-j
        peak=float(speed.max());yaw_rate=float(abs(z[:,12]).max())
    name=lambda file:str(file.relative_to(base))
    pair=dict(arm=arm,site=s,provider=branch,steps=grip['steps'],solver_checks=grip['checks'],
        max_dry=grip['peak_Nm'],mean_dry=float(np.mean(grip['mean_Nm'])),reason=r['reason'],
        complete=r['complete'],qualified=r['qualified'],panels=r['panels'],signed=r['signed'],quiet_ticks=quiet,
        end_ms=t,delta_ms=t-int(old['end_ms']),home_mm=r['home_mm'],heading_deg=r['heading_deg'],
        wall_m=r['wall_m'],gap_mm=r['gap_mm'],body_lead_ms=r['body_lead_ms'],strict500=r['strict500'],
        exact_frames=r['exact_frames'],unknown=r['unknown'],speed_peak=peak,yaw_rate_peak=yaw_rate,
        route=r['route'],origin=old['trace'],trace=r['trace'],rgb=r['rgb'],stand=r['stand'],log=r['log'],
        contact=decision['digest'],path=name(p),frames_path=name(rgb),review_path=name(p.with_name('review.json')),
        control_path=name(folder/(s+'-stand.npz')),receipt_path=name(folder/(s+'-contact.json')),
        device=0)
    if r['qualified']=='1':
        require(r['complete']=='1' and decision['observed']==3 and
                all(v['approved'] and v['packets']==2 for v in events),'approval')
    return pair,[dict(arm=arm,**e) for e in events]

def compare(base,out,n,mode='audit'):
    require(mode in ('check','audit','simulate') and 1<=n<=16,'request')
    out.mkdir()
    with ProcessPoolExecutor(n) as pool:
        items=list(pool.map(grade,[(base,k,s,mode) for k,s in jobs()]))
    rows,events=zip(*items)
    real.table(out/'巡检.csv',rows)
    real.table(out/'逐站.csv',[e for seq in events for e in seq])
    stats=[]
    for k,sites in SCHEDULE.items():
        arm=[r for r in rows if r['arm']==k]
        require(len(arm)==len(sites),'roster')
        stats.append(dict(arm=k,jobs=len(arm),passed=sum(int(r['qualified']) for r in arm),
              completed=sum(int(r['complete']) for r in arm),accepted=sum(int(r['panels']) for r in arm),
              wall_m=min(float(r['wall_m']) for r in arm),gap_mm=min(float(r['gap_mm']) for r in arm),
              steps=sum(r['steps'] for r in arm),exact_frames=sum(int(r['exact_frames']) for r in arm),
              max_home_mm=max((float(r['home_mm']) for r in arm if r['complete']=='1'),default=None)))
    real.table(out/'成绩.csv',stats)
    print('MATCH',mode,len(rows),sum(len(x) for x in events),flush=True)

if __name__=='__main__':compare(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
