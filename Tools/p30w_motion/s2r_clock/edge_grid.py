"""Test a 20 ms cadence after first observed walk command, without folding missing cycles."""
from pathlib import Path
import sys
import numpy as np
from .edge import MS,load,need,transitions,eligible,walks,table


def follow(t):
    need(len(t)>1 and np.min(np.diff(t))>0 and t.dtype==np.int64,'clock')
    out=dict(n=len(t)-1)
    for label,delta in [('first',t[1:]-t[0]-np.arange(1,len(t))*20*MS),('step',np.diff(t)-20*MS)]:
        a=np.abs(delta)/MS
        out.update({label+'_'+k:v for k,v in dict(max_ms=max(a),p95_ms=np.quantile(a,.95),
                      outside_half=int(sum(a>.5)),worst_ns=t[1+int(a.argmax())]).items()})
    return out


def run(inputs,path):
    records,_=load(inputs)
    continuity=[];summary=[]
    for key,w,turns in records:
        t=w['target_send_ns'];x=w['target']
        all_fields,primary=transitions(x)
        quiet,isolated=eligible(t,all_fields)
        solo=np.flatnonzero(all_fields.sum(1)==1)
        single=np.flatnonzero(isolated.any(1))
        need(not primary[solo].any(),'single-axis primary command needs review')
        need(np.array_equal(np.where(all_fields[solo])[1]%4,np.full(len(solo),3)),'not wheel-only')
        need(np.all((x[solo,:,:6]!=x[solo-1,:,:6]).sum((0,1))==[0,0,len(solo),0,0,0]),'not only feedforward')
        data=dict(source=key,field_changes=int(sum(all_fields.any(1))),single_joint=len(solo),
            single_joint_primary=int(sum(primary.sum(1)==1)),only_ff=len(solo),isolated_ff=len(single),
            largest_ff_nm=float(np.max(abs(x[solo,:,2]-x[solo-1,:,2]))) if len(solo) else None)
        summary.append(data)
        for name,(a,b) in turns:
            i,j=next((i,j) for i,j in walks(x) if a<=t[i]<b)
            ids=np.flatnonzero(primary[i:j].any(1))+i
            u=w['se2_ns'];vx=w['se2'][(u>=a)&(u<b),2]
            continuity.append(dict(turn=name,start_ns=a,first_walk_ns=t[i],enter_ms=(t[i]-a)/MS,
                     yaw_abs_median=np.median(np.abs(vx)),yaw_abs_max=max(abs(vx)),**follow(t[ids])))
    table(path/'逐帧顺推.csv',continuity)
    table(path/'全档单轴.csv',summary)
    print('first-grid residuals',[(r['turn'],r['first_max_ms'],r['first_outside_half']) for r in continuity])


if __name__=='__main__':
    *args,dest=map(Path,sys.argv[1:])
    run(args,dest)
