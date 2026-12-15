"""Short one-frame substitution stress test. Offline comparison with shared future measured states."""
from pathlib import Path
import sys
import numpy as np
from .policy import MS, prior, require, export
from .policy_forecast import Inputs, measured, predict
from .policy_parts import align
from s2r_transfer.timed import load_raw


def pulse(real,free,j,mask):
    changed=Inputs(*(v.copy() for v in real))
    for a,b in zip(changed,real.replace(free,mask)):
        a[j]=b[j]
    return changed


def series(a,sl):
    return Inputs(*(v[sl] for v in a))


def run(path,base,out):
    raw=load_raw(path)
    rows=[]
    for group in (1,2):
        c=prior.clip(raw,group-1)
        free=dict(np.load(base/f'g{group}_hold.npz'))
        j=align(free['tick_ns'],c['t'])
        require(free['fired'][j].all() and np.array_equal(c['walk'],free['walk'][j]),'phase')
        obs=free['observation'][free['fired'].cumsum()[j]-1]
        b=Inputs(obs[:,:3],obs[:,3:6],obs[:,6:22],obs[:,22:],free['sim_mit'][j-1])
        a=measured(raw,c)
        speed=free['shaped'][j]
        for side,(start,end) in zip(('L','R'),raw['turn_command_board_ns'][2*group-2:2*group]):
            for offset in (3000,6000,8000):
                at=c['t'].searchsorted(start+offset*MS)
                sl=slice(at-8,at+51)
                t=c['t'][sl]
                require(len(t)==59 and max(t)<end and c['walk'][sl].all(),'moving window')
                teach=np.arange(len(t))<=8
                real,sim=series(a,sl),series(b,sl)
                def model(inputs):
                    return prior.active(predict(inputs,c['walk'][sl],speed[sl],teach))[8:]
                ref=model(real)
                for mask,label in [(1,'imu'),(2,'legs'),(4,'wheels'),(7,'state'),(8,'action'),(15,'all')]:
                    changed=model(pulse(real,sim,8,mask))
                    diff=changed-ref
                    for k in (0,1,4,5,10,25,50):
                        rms=lambda x:float(np.mean(x*x)**.5)
                        rows.append(dict(group=group,side=side,offset_ms=offset,channel=label,
                                   event=int(at),step=k,age_ms=(t[k+8]-t[8])/MS,
                                   legs=rms(diff[k,:12]),wheels=rms(diff[k,12:]),
                                   front=rms(diff[k,12:14]),rear=rms(diff[k,14:])))
    export(out/'pulse.csv',rows)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
