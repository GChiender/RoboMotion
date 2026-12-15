"""Post-hoc fixed cutoff versus packet skips. Fit only C and report D with no reselection."""
from pathlib import Path
import sys,json
import numpy as np
from .last_replay import measured,infer,err,rms,read,labels,DEV,CHECK,clock,prior,HERE,store,require,sha


def main(out):
    clock.WORK=HERE
    d=prior.Driver('zero')
    trial={}
    guards=range(0,1501,50)
    for keys in (DEV,CHECK):
        for k,raw,args,_ in read(keys):
            for e,at in labels(raw,k).items():
                mt,truth,get=measured(raw,args,d,at)
                rows=[]
                for us in guards:
                    x,t,u,ok=get(0,0,1450,0,us)
                    y=infer(d,x)
                    s=err(y,truth)
                    require(ok and np.all(t<mt-us*1000) and np.all(u<mt-us*1000),'noncausal')
                    rows.append(dict(us=us,leg=s['leg'],wheel=s['wheel'],peak=float(s['paired_peak']),
                                 max_jump=float(s['max_jump']),exact=s['paired_exact'],
                                 joint_age_us=((mt-t)/1000).tolist(),imu_age_us=((mt-u)/1000).tolist()))
                trial[e]=rows
        if keys==DEV:
            def cost(i):
                rows=[trial[k][i] for k in DEV]
                return (-sum(r['exact'] for r in rows),rms([r['leg'] for r in rows]),rms([r['wheel'] for r in rows]))
            best=min(map(cost,range(len(guards))))
            ties=[i for i in range(len(guards)) if cost(i)==best]
            pick=ties[(len(ties)-1)//2]
    store(out/'截止.json',dict(rows=trial,selected_us=guards[pick],ties_us=[guards[j] for j in ties],
           scope='Post-hoc 0..1500 us sensitivity, maximize paired hits on C then minimize pooled leg and wheel error. Lower middle tie.'))
    print('guard_us',guards[pick],guards[ties[0]],guards[ties[-1]])
    for event,values in trial.items():print(event,values[pick]['peak'],values[pick]['max_jump'])


if __name__=='__main__':main(Path(sys.argv[1]))
