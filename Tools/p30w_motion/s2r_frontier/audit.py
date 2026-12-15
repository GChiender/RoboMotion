"""Verify sealed rollout data, replay delayed inputs without controller classes."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
from s2r_margin import verify,compare
from s2r_mission.branch import csv_out,read
from .batch import m,require,arm,dataset,MODES

def signal(xy,start,n,lag,aligned):
    if min(start,n,lag)<0 or start+n>len(xy):raise ValueError('outside time series')
    # For aligned holds the first valid pose is a dummy constant over the
    # missing prefix. It is only used in the zero-displacement test.
    indices=np.maximum(start if aligned else 0,np.arange(start,start+n)-lag)
    return xy[indices]

def audit(job,mode="hybrid"):
    o,root,maps,period,key,item=job
    site,dyn,kind=key
    require((item['site'],item['model'],item['arm'],item['case'])==(site,dyn,arm(kind),'normal'),'job mismatch')
    home=root/kind/arm(kind)
    case=home/'45/normal'/item['entry']['row']['folder']
    cfg=m.load(case/'result.json')
    require(mode in ('hybrid','gpt') and cfg['mode']==mode and cfg['attempts']==(['TIMEOUT','OK'] if mode=='hybrid' else ['OK']),'wrong provider')
    f=case/cfg['name']/'trace.npz'
    with np.load(f) as z:
        ob=z['observations']; cmd=z['command']; req=z['requested']
        require(np.array_equal(ob[:,0],20*np.arange(len(ob))),'clock')
    lag,aligned=MODES[kind]
    target=verify.target
    moments=[]
    def reconstruct(mode,wheel,samples,goal,h):
        k=int(samples[0,0])//20
        require(np.array_equal(ob[k:k+len(samples)],samples),'interval')
        data=samples.copy()
        data[:,2:4]=signal(ob[:,2:4],k,len(data),lag//20,aligned)
        flow=target('base' if kind=='base' else 'common',wheel,data,goal,h)
        fire=np.flatnonzero(abs(flow[:,0])>1.e-12)
        travel=np.linalg.norm(samples[:,2:4]-samples[0,2:4],axis=1)
        crossings=np.flatnonzero(travel>.035)
        stamp=None if not len(fire) else int(fire[0])
        if stamp is not None and aligned:
            require(len(crossings)>0 and stamp-int(crossings[0])==lag//20,'not synchronized')
        moments.append(dict(part=root.name,site=site,model=dyn,method=kind,start=k*20,length=len(data),
            lag_ms=lag,effective_anchor_ms=(k if aligned else max(0,k-lag//20))*20,
            visible_cross_ms=20*int(crossings[0]) if len(crossings) else None,
            intervention_ms=20*stamp if stamp is not None else None,
            early=int(stamp is not None and (not len(crossings) or stamp<crossings[0])),
            missed=int(stamp is None and bool(len(crossings))),max_xy_mm=travel.max()*1000,
            peak_nm=abs(flow).max()))
        return flow
    with patch.object(verify,'target',reconstruct):
        r,steps,resets,photos,holds=verify.verify((o,root,kind,maps,period,item))
    r.update(method=kind,part=root.name,lag_ms=lag,aligned=int(aligned),early=sum(a['early'] for a in moments),
             missed=sum(a['missed'] for a in moments),engaged=sum(a['intervention_ms'] is not None for a in moments))
    r['path']=str(Path(root.name)/r['path'])
    r['residual_ms']=None
    if r['review_ms'] is not None:
        j=r['review_ms']//20
        rem=abs(cmd[j:])
        require(len(rem) and not req[j:].any() and not ob[j:,17].any() and not rem[-1].any()
                and (np.diff(rem,axis=0)<=1.e-12).all(),'post-veto permission')
        r['residual_ms']=int((rem.max(1)>1.e-10).sum())*20
    require(not r['invalid_steps'] and not r['invalid_restarts'] and not r['over_steps'],'bad acceptance')
    return [r],steps,resets,photos,holds,moments

def run(o,root,out,n):
    maps,plan=dataset(o,root.name)
    require(m.load(root/'地图.json')==maps and m.load(root/'冻结.json')==plan,'sealed settings')
    rows=m.load(root/'完成.json')
    jobs=plan['jobs']
    for (s,d,k),r in zip(jobs,rows,strict=True):
        folder=root/k/arm(k)
        require(m.load(folder/f'{s}_{d}_normal.json')==r,'receipt')
        require(m.load(folder/'45/normal/normal/bounded/地图.json')==maps,'geometry')
    with ProcessPoolExecutor(n) as pool:
        data=list(pool.map(audit,[(o,root,maps,plan['noise'],j,r) for j,r in zip(jobs,rows)]))
    out.mkdir()
    for i,table in enumerate(('任务','回执','恢复','点检','停车','时序')):
        entries=[r for a in data for r in a[i]]
        require(len(entries) and all(set(r)==set(entries[0]) for r in entries),'schema')
        csv_out(out/(table+'.csv'),entries)
        print(table,len(entries))

if __name__=='__main__':run(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
