"""Post-run audit of asynchronous decisions, simulated robot state and all task receipts."""
import json,sys
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
from s2r_dispatch import audit as previous
from s2r_dispatch.audit import require,sha,load,physical,csv_out
from .schedule import PROFILES,MS,original
from .route import FAULTS


def eligible(t,fault,age,streak,proof,front,rear):
    return (t>=0)&(fault==0)&(age>=0)&(age<=230)&(streak>=3)&(proof==1)&(front==0)&(rear==0)


@lru_cache(maxsize=1)
def costs(cam):
    rows=original(cam)[1:]
    return np.array([(r['ready_ns']-r['received_ns'],r['age_ns'],r['conversion_ns']) for r in rows],dtype='i8')


def decisions(z,path,profile,cam,case):
    ob=z['observations']
    n=len(ob)
    with np.load(path/'async.npz') as a:
        frames,updates,g=a['capture'],a['updates'],a['gyro']
    require(list(z['columns'])==previous.audit.COLUMNS and np.isfinite(ob).all(),'observations')
    require(np.array_equal(ob[:,0],np.arange(n)*20) and np.array_equal(updates[:,0],np.arange(-30,n+1)*20),'ticks')
    require(np.array_equal(g[:,1],g[:,0]-5) and np.all(np.diff(g[:,0])==20),'gyro samples')
    require(np.all(np.linalg.norm(g[-n-1:-1,2:],axis=1)[ob[:,6]==1]<=.05),'spin')
    fid,t,stamp,delivery,front,rear,copies=frames.T
    require(np.array_equal(fid,np.arange(len(fid))) and np.array_equal(t,100*fid-600),'capture clock')
    f=costs(cam)
    if len(f)<len(t):
        f=np.vstack([f,np.tile([max(f[:,0]),0,100000],(len(t)-len(f),1))])
    svc,age,margin=f[:len(t)].T
    captured=(t-4)*MS
    cap,pct=PROFILES[profile]
    if cap is None:expected=captured+age
    else:
        # Independent FIFO reconstruction with prefix maxima.
        complete=np.cumsum((svc*pct+99)//100)
        wait=np.maximum.accumulate(captured+cap*MS-np.r_[0,complete[:-1]])
        expected=wait+complete
    if case=='deadline':expected[t==700]=captured[t==700]+260*MS
    available=stamp!=-1
    require(np.all(delivery[available]==expected[available]),'delivery')
    if case=='clock':captured[t==700]=expected[t==700]+1
    require(np.array_equal(stamp[available],captured[available]),'stamp')
    require(np.array_equal(copies>0,available&~((t==700)&(case=='gap'))),'loss')
    # The exported raw fields may include a repeated display pair after trace exhaustion.
    # Use the source-aware capture array, never a repeated display row, for the audit.
    table=updates[30:-1]
    require(np.array_equal(ob[:,15:17],table[:,1:3]) and np.array_equal(ob[:,11],1-table[:,6]),'observation')
    j=table[:,1].astype(int)
    accepted=ob[:,17]==1
    req=z['requested']
    command=z['command']
    require(not req[~accepted].any() and np.all(ob[accepted,9:11]==1) and not ob[accepted,18].any()
         and not ob[accepted,7].any() and ob[accepted,19].all(),'permission')
    require(np.all(eligible(ob[:,0],table[:,7],table[:,2],table[:,3],table[:,6],ob[:,13],ob[:,14])[accepted]),'fresh')
    require(np.all(j[accepted]>=2),'history')
    active=j[accepted]
    for k in (active,active-1,active-2):
        require(np.all((front[k]==0)&(rear[k]==0)&(copies[k]==1)),'fresh pair history')
    pos=ob[accepted,0]*MS
    require(np.all(delivery[active]<=pos) and np.all(pos+20*MS<=stamp[active]+250*MS-margin[active]),'causal')
    require(np.all((pos-stamp[active]+margin[active])/MS==ob[accepted,16]),'offset')
    if case=='normal':
        present=np.flatnonzero(copies)
        sel=present[np.searchsorted(delivery[present],pos,'right')-1]
        require(np.array_equal(sel,active),'latest frame')
    bound=np.array([.02,.02,.04])
    before=np.vstack([np.zeros(3),command[:-1]])
    require(np.allclose(command,before+np.clip(req-before,-bound,bound),rtol=0,atol=1.e-12),'commands')
    require(z['mit'].shape==(n,16,6) and len(set(z['axis']))==16 and np.isfinite(z['mit']).all(),'axes')
    return ob


def stop(q,ob,cmd,at):
    i=at//20
    before=q[i,:2]
    allowed=np.flatnonzero(ob[i:,17])
    end=i+int(allowed[0]) if len(allowed) else len(cmd)
    halt=np.flatnonzero(~cmd[i:end].any(1))
    still=physical(q)
    reached=np.flatnonzero(still[i:end+1])
    return dict(veto_at=at,zero_ms=int(halt[0])*20 if len(halt) else None,
          stable_ms=int(reached[0])*20 if len(reached) else None,
          stop_mm=float(np.max(np.linalg.norm(q[i:end+1,:2]-before,axis=1))*1000),
          moving=float(np.linalg.norm(q[i,7:9])),resume_at=end*20 if len(allowed) else None)


def check(job):
    root,cam,site,rec,part=job
    profile=rec['profile']
    folder=root/profile/rec['folder']
    result=load(folder/'case.json')
    require(all(rec[k]==v for k,v in result.items()) and sha(folder/'async.npz')==rec['additional'],'result')
    path=folder/result['name']
    case=result['case']
    log=load(path/'review.json')
    def runcheck(z):return decisions(z,folder,profile,cam,case)
    def valid(r):
        return r['returned'] and not r['review'] and r['acks']==r['tasks'] and r['points']==3
    with np.load(path/'trace.npz') as z:
        q=np.vstack([z['warm'][-1],z['plant'][:,:13]])
        cmd=z['command']
        target=z['requested']
        ob=z['observations']
        if not rec['attempts']:
            runcheck(z)
            require(sha(path/'trace.npz')==rec['npz'] and sha(path/'review.json')==rec['decision']
              and not target.any() and not cmd.any() and log['fault']=='image_deadline'
              and not log['replies'] and all(v['status']=='REVIEW' and 'STOP' in v['effects']
              and not v['permit'] for v in log['events']),'preflight')
            acks=rest=lights=[]
            passed=False
            review=0
        else:
            with patch.object(previous.audit,'verify',runcheck),patch.object(previous,'verdict',valid):
                row,acks,rest,lights=previous.trial((folder,site,result))
            require(not any(row[x] for x in ('unsafe','issues','after_review','bad_restart','unsound')),'unsafe')
            passed=valid(row)
            review=row['review_ms']
    permit=ob[:,17].astype(bool)
    onset=np.flatnonzero(permit[:-1]&~permit[1:]&ob[1:,7].astype(bool))+1
    stoppage=dict(veto_at=None,zero_ms=None,stable_ms=None,stop_mm=None,moving=None,resume_at=None)
    if len(onset):stoppage=stop(q,ob,cmd,int(onset[0])*20)
    elif review is not None:stoppage=stop(q,ob,cmd,review)
    end=log['reason']
    if review is not None:require(not target[review//20:].any(),'nonzero after review')
    spent=float(ob[permit,16].max()) if permit.any() else None
    xyz=[p['spin_xyz'] for p in acks]
    summary=dict(part=part,profile=profile,site=rec['site'],model=rec['model'],case=case,
          end=end,complete=int(passed),steps=len(acks),checks=len(lights),resumes=len(rest),
          review_ms=review,permitted=int(permit.sum()),ticks=len(ob),last_ms=len(ob)*20,
          max_age_ms=spent,xyz_max=max(xyz,default=None),xyz_over=sum(x>.05 for x in xyz),
          final_still=int(physical(q)[-1]),zero_at_end=int(not cmd[-1].any()),**stoppage,trace=rec['npz'])
    for p in acks+rest+lights:p.update(profile=profile,part=part)
    return summary,acks,rest,lights


def main(cam,maps,path,out,part):
    sites=load(maps)
    results=load(path/'results.json')
    needed={'full':120,'compare':40,'failure':56,'tail':2,'pilot':8}
    require(len(results)==len(set((r['folder'],r['profile']) for r in results))==needed[part],'denominator')
    jobs=[(path,cam,sites[r['site']],r,part) for r in results]
    with ProcessPoolExecutor(4) as pool:rows=list(pool.map(check,jobs))
    out.mkdir()
    for name,col in zip(('任务','到位','恢复','点检'),zip(*rows),strict=True):
        data=list(col) if name=='任务' else [v for x in col for v in x]
        if data:csv_out(out/(name+'.csv'),data)
    print(part,len(rows),sum(u[0]['complete'] for u in rows),sum(len(u[1]) for u in rows))


if __name__=='__main__':main(*map(Path,sys.argv[1:5]),sys.argv[5])
