"""Recompute the two providers' transport cut and measure stop dynamics in simulation."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from . import link,missions as r,audit
from .branch import m,sim,require,csv_out
from s2r_precision import verify

def stop_profile(k,command,body,speed,spin):
    require(k>=0 and k<len(command) and len(command)+1==len(body) and
            len(speed)==len(spin)==len(command),'time base')
    nz=np.flatnonzero(command[k:].any(1))
    zero=k+(int(nz[-1])+1 if len(nz) else 0)
    idx=None
    for start in range(zero,len(command)-24):
        if (speed[start:start+25]<=.01).all() and (spin[start:start+25]<=.05).all():
            idx=start
            break
    travel=np.linalg.norm(body[k:,:2]-body[k,:2],axis=1)*1000
    return dict(zero_ms=(zero-k)*20,quiet_ms=(idx-k)*20 if idx is not None else None,
        confirmed_ms=(idx-k+25)*20 if idx is not None else None,peak_mm=float(travel.max()),
        end_mm=float(travel[-1]),over_after=int(idx is not None and
              ((speed[idx+25:]>.01).any() or (spin[idx+25:]>.05).any())))

def verify_one(job):
    o,src,root,model,maps,period,row=job
    case=row['plan']
    s=case['site']
    item=row['item']
    folder=root/case['name']
    arm=folder/'policy'
    require(m.load(arm/(s+'_sr9.json'))==item and row['beat']==m.sha(folder/(s+'.npz')),'manifest')
    with np.load(folder/(s+'.npz')) as z:beats=z['heartbeat']
    nominal=src/'闭环/policy'
    ref=audit.locate(nominal,m.load(nominal/(s+'_sr9.json'))['entry'])[1]
    require(m.sha(ref/'trace.npz')==case['baseline'],'nominal')
    rec=item['entry']
    p,f=audit.locate(arm,rec)
    h=m.load(p/'result.json')
    require(h['mode']==case['mode'] and h['attempts']==(['TIMEOUT','OK'] if h['mode']=='hybrid' else ['OK']),'providers')
    require(m.sha(p/'actions.npz')==item['actions'],'policy log')
    with verify.calibration('lens'):
        info,_,_,_=m.score.single((arm,maps,o/'视觉/本台图像时序01',45,rec,period))
    t=beats[:,0]
    last=case['last']
    report=dict(**case,reason=h['end'],trace=info['trace'],steps=info['steps'],strict=info['strict'],
        expired=None,request_stop=None,zero_ms=None,quiet_ms=None,confirmed_ms=None,
        peak_mm=None,end_mm=None,over_after=None,reconnect=None,post_permits=None)
    with np.load(f/'trace.npz') as z,np.load(p/'hold.npz') as hold,np.load(p/'actions.npz') as a,np.load(ref/'trace.npz') as refz:
        cmd=z['command']
        ob=z['observations']
        log=m.load(f/'review.json')
        log['initial_xy']=maps[s]['start']
        audit.replay(ob,z['requested'],log,a['log'],a['decision'],model)
        require(np.array_equal(t,np.arange(len(cmd)+1)*20) and np.array_equal(beats[:,1],t) and
            np.array_equal(ob[:,19],beats[:-1,3]),'heartbeat source')
        if last is None:
            require((beats[:,2]==t).all() and (beats[:,3]==1).all() and
                    info['trace']==case['baseline'],'different dispatch')
            return report
        fail=last+220
        k=fail//20
        require(np.array_equal(beats[:,2],np.where((t>last)&(t<last+320),last,t)) and
            np.array_equal(beats[:,3],t<fail) and t[-1]>last+320,'connection latch')
        require(h['end']=='expired' and info['review_ms']==fail and not z['requested'][k:].any()
            and not ob[k:,17].any(),'request after expiry')
        for name in ['command','plant','mit','requested','torques','observations']:
            require(np.array_equal(z[name][:k],refz[name][:k]),'prefix')
        require(np.array_equal(z['plant'][k-1],refz['plant'][k-1]),'start pose')
        report.update(expired=fail,request_stop=fail,reconnect=last+320,post_permits=int(ob[k:,17].sum()))
        body=np.vstack([z['warm'][-1],z['plant'][:,:13]])
        report.update(stop_profile(k,cmd,body,hold['peak_xy'][160:],hold['peak_spin'][160:]))
        return report

def main(o,src,root,dest,n):
    maps,data,meta=r.inputs(o,src/'训练')
    spec=m.load(root/'冻结.json')
    require(spec['code']==link.files() and spec['model']==r.POLICY and
        spec['original']==m.sha(src/'闭环/冻结.json') and spec['jobs']==link.cases(src/'闭环'),'design')
    jobs=[]
    for a,b in zip(spec['jobs'],m.load(root/'运行.json'),strict=True):
        require(a==b['plan'],'order')
        jobs.append((o,src,root,data,maps,meta['noise_ticks'],b))
    with ProcessPoolExecutor(n) as pool:rows=list(pool.map(verify_one,jobs))
    for a in rows:
        if a['mode']=='gpt' and a['last'] is not None:
            base=next(q for q in rows if q['mode']=='hybrid' and q['site']==a['site'] and q['offset']==a['offset'])
            require(a['trace']==base['trace'],'unmatched outage')
    csv_out(dest,rows)
    print('checked',len(rows),'forced',sum(a['last'] is not None for a in rows))
if __name__=='__main__':main(*map(Path,sys.argv[1:5]),int(sys.argv[5]))
