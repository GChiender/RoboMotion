"""Closed-loop check, outputs only. No future measured state enters the plant or actor."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import sys
import numpy as np
from s2r_driveclock import rollout as roll
from s2r_driveclock.plant import Monitor,sim,sample
from .motor import Filter
from .segment import MS,STEP,require,BASE,records,extract,output,real
from .grid import load
from . import sight

def integrate(k,r,a,d,t):
    prior=Monitor.setup
    step=Monitor.step
    f=Filter(t)
    info=[]
    def init(self,runner,*args):
        value=prior(self,runner,*args)
        self.wheels=np.asarray(runner.world.ai[-4:])
        require(self.wheels.shape==(4,) and runner.world.model.opt.timestep==.0005,'wheel actuators')
        return value
    def advance(self,m,data):
        if self.ready:
            y=data.ctrl[self.wheels]
            v=f.step(y)
            data.ctrl[self.wheels]=v
            info.append(float(max(abs(y-v))))
        return step(self,m,data)
    with patch.object(Monitor,'setup',init),patch.object(Monitor,'step',advance):
        z,previous,n=roll.forecast(k,r,a,d)
    require(len(info)==len(z['history']) and bool(t)==bool(max(info)),'filtered torque')
    return z,previous,n,max(info)

def per_axis(key,lag,tau,raw,args,z,on,off):
    t=raw['send_ns']
    sel=(t>=on)&(t<off+200*MS)
    names=args['names']
    order=roll.order(raw['joint_names'],names)
    x=z['history']
    grid=args['t'][0]+np.arange(len(x))*STEP
    ph=sample(grid,x,t[sel],STEP)
    delta=np.c_[ph[:,10:22],ph[:,38:]]-raw['pose'][sel][:,order]
    return [dict(clip=key,lag=lag,tau=tau,axis=name,unit='rad' if j<12 else 'rad/s',
          rmse=real.rms(delta[:,j]),bias=float(delta[:,j].mean()),peak=float(max(abs(delta[:,j])))) for j,name in enumerate(names)]

def work(job):
    case,(lag,tau)=job
    if case is None:
        r,a,_=roll.ref.source('D12')
        key='D1'
        parts=[('D'+x['pulse'],int(x['start_ns']),int(x['stop_ns'])) for x in real.load_rows(roll.lat.INDEX/'脉冲.csv')
                  if x['clip']=='D' and int(x['pulse']) in (7,8,9,10)]
    else:
        key,on,off,r,a,*_=case
        parts=[(key,on,off)]
    z,prev,n,peak=integrate(key,r,a,lag,tau)
    result=[]
    vision=[]
    axes=[]
    clock=a['t'][0]+np.arange(len(z['history']))*STEP
    for name,on,off in parts:
        entry=roll.evaluate(name,lag,r,a,z,prev,n,on,off)
        entry.update(tau=tau,filter_peak=peak)
        result.append(entry)
        axes.extend(per_axis(name,lag,tau,r,a,z,on,off))
        if name in sight.EVENTS:
            vision.extend(dict(row,lag=lag,tau=tau) for row in sight.evaluate(name,clock,z['history'][:,7:10]))
    print(key,lag,tau,len(vision),flush=True)
    return result,vision,axes

def run(fit,dest,n):
    pair=load(fit)
    roster=sorted({(0,0),*pair})
    jobs=[(case,arm) for case in [None]+[extract(*j) for j in records()[0]] for arm in roster]
    with ProcessPoolExecutor(n) as pool:done=list(pool.map(work,jobs))
    table,vision,axes=[[r for item in done for r in item[i]] for i in range(3)]
    base={r['clip']:r for r in real.load_rows(BASE/'整段/整段.csv') if r['lag']=='0'}
    require(len(table)==12*len(roster) and len(axes)==16*len(table) and len(vision)==len(table),'all trials')
    for row in table:
        if not row['tau'] and not row['lag']:
            ref=base[row['clip']]
            require(all(str(row[k])==v for k,v in ref.items()),'unchanged control')
    dest.mkdir(exist_ok=False)
    for label,rows in [('自由仿真',table),('双摄',vision),('关节',axes)]:output(dest,label,rows)

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
