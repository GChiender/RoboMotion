"""Counterfactual lead-time study for known world paths. Never used by the patrol controller."""
import math,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
from s2r_reserve.learn import g,sim,m,age,csv_out,require,read,sha,write
from . import spacing,near,run

def threshold(samples):
    result=None
    for i,(t,gap) in enumerate(samples):
        if t!=i*80 or not math.isfinite(gap):raise ValueError('grid')
        if gap<=0:result=None
        elif result is None:result=t
    return result

def branch(args):
    base,out,cfg,r,lead=args
    s=r['site'];arm=r['arm']
    src=base/r['source']
    require(sha(src)==r['trace'],'trace')
    c=near.config(cfg,s,'near')
    scene=cfg['maps'][s]
    first=c['at']//20
    b=int(r['appearance_ms'])//20
    d=int(r['deny_ms'])//20
    k=d if lead is None else b-lead//20
    require(0<=k<=d and first<=b<=d,'timeline')
    fine=base/'近距/near'/arm/(s+'-body.npz')
    require(sha(fine)==r['pose'],'pose')
    with np.load(fine) as f:qref=f['q']
    goals=run.e.receipts.read(src.with_name('review.json'))['tasks']
    with np.load(src) as z:
        history,ref,orders,ob,warm=(z[key] for key in ('command','plant','mit','observations','warm'))
    step=g.mj.mj_step
    states=[];controls=[];mitlog=[];qlog=[]
    def measure(model,data):
        step(model,data)
        if j>=first:qlog.append(data.qpos[:7].copy())
    with patch.object(g.hold_plant,'Hold',g.d.ramp.Ramp),patch.dict(sim.gc.EXTRA,g.SURF),patch.object(
         g.hold_plant,'mu',g.mu),patch.object(g.grade,'mu',g.mu),m.scenario('lens'),patch.object(g.mj,'mj_step',measure):
        w,p=sim.setup(scene,'DW','sr9')
        original=w.actor.step
        keeper=age.delayed(100,True)('ramp')
        def command(omega,gravity,q,v,u):
            raw=original(omega,gravity,q,v,u)
            if j<-80:return raw
            if j<0:return m.watch.Bounded.apply(keeper,u,q[-4:],v[-4:],raw)
            x,y,h,_=sim.packet(w)
            _,goal,head,_=goals[0]
            keeper.observe(x,y,sim.gc.heading(sim.instant(x,y,h)),goal,head)
            return keeper.apply(u,q[-4:],v[-4:],raw)
        w.actor.step=command
        u=np.zeros(3)
        for j in range(-160,first+260):
            if j==first:qlog.append(w.data.qpos[:7].copy())
            if 0<=j<k:u=history[j].copy()
            elif j>=k:u+=np.clip(-u,[-.02,-.02,-.04],[.02,.02,.04])
            mit,hit=p.step(w,u)
            state=np.r_[w.data.qpos[:7],w.data.qvel[:6],w.data.qpos[w.qi],w.data.qvel[w.vi]]
            require(not hit and not hasattr(p,'issue'),'physical issue')
            if j<0:require(np.array_equal(state[:13],warm[j+160]),'warm')
            else:
                if j<k or lead is None:
                    require(np.array_equal(state,ref[j]) and np.array_equal(mit,orders[j]) and
                        np.array_equal(u,history[j]),'mismatch '+str((s,arm,lead,j)))
                states.append(state);controls.append(u.copy());mitlog.append(mit.copy())
    q=np.array(qlog)
    if lead is None:require(np.array_equal(qref,q),'pose baseline')
    gap=spacing.inspect(c,q)[3]
    freeze=spacing.inspect(c,np.repeat(qref[40*(b-first)][None,:],len(q),axis=0))[3].min()
    cross=np.flatnonzero(gap<=0)
    file=out/(f'{s}-{arm}-'+('reference' if lead is None else str(lead))+'.npz')
    with file.open('xb') as f:
        np.savez_compressed(f,command=controls,plant=states,mit=mitlog,pose=q)
    return dict(site=s,arm=arm,reference=int(lead is None),lead_ms=(b-k)*20,stop_at_ms=k*20,
        first_ms=b*20,first_conflict_ms=(c['at']+.5*int(cross[0])) if len(cross) else None,
        frozen_mm=float(1000*freeze),gap_mm=float(gap.min()*1000),file=file.name,sha=sha(file),source=r['trace'])

def run_all(base,out,n):
    cfg,model=near.design()
    rows=[r for r in read(base/'核验/任务.csv') if r['kind']=='near' and r['arm'] in ('prior','sector')]
    require(len(rows)==16 and cfg==run.e.receipts.read(base/'近距/设计.json'),'plan')
    jobs=[(base,out,cfg,r,k) for r in rows for k in (None,*range(0,641,80))]
    out.mkdir()
    write(out/'试验.json',dict(sources={p.name:sha(p) for p in (Path(__file__),Path(spacing.__file__),run.HERE/'warning.md',base/'核验/任务.csv')},
          trials=[[r['site'],r['arm'],k] for _,_,_,r,k in jobs]))
    with ProcessPoolExecutor(n) as pool:data=list(pool.map(branch,jobs))
    csv_out(out/'分支.csv',data)
    result=[]
    for i in range(0,len(data),10):
        r=data[i]
        least=threshold([(a['lead_ms'],a['gap_mm']) for a in data[i+1:i+10]])
        result.append(dict(site=r['site'],arm=r['arm'],frozen_mm=r['frozen_mm'],initial_mm=r['gap_mm'],
           instant_mm=data[i+1]['gap_mm'],lead_ms=least))
    csv_out(out/'余量.csv',result)
    print('branches',len(data),'checked',len(result))
if __name__=='__main__':run_all(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
