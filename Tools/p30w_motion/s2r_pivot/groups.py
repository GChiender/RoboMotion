"""A complete five-way MIT intervention matrix conditioned on the same free simulation."""
import numpy as np
from math import comb
import sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from . import fork,free,tapes
from .context import HERE,write
from .free import MS,require,sha,DEV,CHECK
from s2r_prefix.turns import angles
from s2r_sweep.clock_review import table

NAMES=('FR_RL_hip','FL_RR_hip','thigh','calf','wheel')
BITS=np.array([2,1,1,2,*([4]*4),*([8]*4),*([16]*4)])

def contribution(values):
    if values.shape!=(32,) or not np.isfinite(values).all():raise ValueError('matrix')
    out=np.zeros(5)
    for bit in range(5):
        for j in range(32):
            if j&(1<<bit):continue
            out[bit]+=(values[j+(1<<bit)]-values[j])/(5*comb(4,j.bit_count()))
    np.testing.assert_allclose(sum(out),values[-1]-values[0],atol=1e-10)
    return out

def worker(job):
    path,task=job
    k,args,p,blocks,arm=task
    w,ref,delay,cuts=free.parent(*task)
    rows=[]
    for name,start,t,dense in cuts:
        at,tx,u=blocks[name]
        source=path/(name+'_full.npz')
        with np.load(source) as f:before=f['x']
        np.testing.assert_array_equal(before[0],dense)
        sim=tapes.held(ref['tick'],ref['mit'],t[:-1],delay)
        require([x[:2] for x in ref['axes']]==['FL','FR','RL','RR']*4,'order')
        for lead in [0,100]:
            raw=tapes.combined(t[:-1],delay,at-lead*MS,sim,tx,u,'all')
            results=calculate(w,start,t,sim,raw,at,lead,before)
            rows.extend(dict(event=name,lead=lead,mask=j,**z) for j,z in enumerate(results))
            print(name,lead,len(results),flush=True)
    return rows

def calculate(w,start,t,sim,raw,at,lead,ref):
    from .free import mj
    import copy
    nc={0:0,15:4 if not lead else 1,16:5 if not lead else 2,31:6 if not lead else 3}
    trials=[]
    for mask in range(32):
        tape=np.where(((BITS&mask)!=0)[None,:,None],raw,sim)
        d=copy.copy(start)
        qs=np.empty((len(t),4))
        cap=np.minimum(tape[:,:,5],w.limit)
        for i,x in enumerate(tape):
            qs[i]=d.qpos[3:7]
            q,dq,ff,kp,kd,_=x.T
            tau=ff+kp*(q-d.qpos[w.qi])+kd*(dq-d.qvel[w.vi])
            d.ctrl[w.ai]=np.clip(tau,-cap[i],cap[i])
            mj.mj_step(w.model,d)
        qs[-1]=d.qpos[3:7]
        require(not any(z.number for z in d.warning),'unstable')
        if mask in nc:np.testing.assert_array_equal(qs,ref[nc[mask],:,3:7])
        a,b=angles(t,qs[:,[1,2,3,0]],at+np.array([0,100,400])*MS)
        trials.append(dict(first=a,last=b,total=a+b))
    return trials

def main(path,out,n):
    out.mkdir()
    rows=[];summary=[]
    source=dict(plan=sha(HERE/'分轴计划.md'),code=sha(Path(__file__)),base=sha(path/'D.json'),groups=NAMES)
    write(out/'设计.json',source)
    for keys in (DEV,CHECK):
        tasks=[(path,free.inputs(k,raw,args,events,'full')) for k,raw,args,events in free.source(keys)]
        with ProcessPoolExecutor(n) as pool:
            for r in pool.map(worker,tasks):rows.extend(r)
    for event in free.EVENTS:
        for lead in (0,100):
            group=[r for r in rows if r['event']==event and r['lead']==lead]
            require([r['mask'] for r in group]==list(range(32)),'matrix')
            for col in ('first','last','total'):
                y=np.array([r[col] for r in group])
                for j,value in enumerate(contribution(y)):
                    changes=[y[k+(1<<j)]-y[k] for k in range(32) if not k&(1<<j)]
                    summary.append(dict(event=event,lead=lead,stage=col,axes=NAMES[j],base=y[0],all_real=y[-1],
                        contribution=value,alone=changes[0],last=changes[-1],lowest=min(changes),highest=max(changes)))
    table(out,'组合',rows)
    table(out,'贡献',summary)

if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
