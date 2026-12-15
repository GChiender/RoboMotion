from pathlib import Path
from s2r_stride.stride import *
from s2r_sweep.seeded import direction
from s2r_contact import policy_clock as pc,policy
from s2r_cycle import policy_rebuild as rebuild
from s2r_cycle.reclock import PHASE
pc.WORK=Path(__file__).parent
k,r,a,_=next(free.source(CHECK))
o=int(a['t'][0]);order=[list(r['joint_names']).index(n) for n in a['names']]
tt=r['raw_target_send_ns'];u=r['raw_target'];j0,j1=tt.searchsorted([o-2200*MS,o+480*MS])
ids=rebuild.ticks(u[j0:j1])+j0
ux=np.arange(ids[0],ids[-1]+1,5)
tx=tt[ux]
walk=u[ids,3,4]==3
ts=tt[ids]
at=(ids-ids[0])//5
print('constants',PHASE,rebuild.CFG)
print('real edges',[(ts[i]-o)/MS for i in np.flatnonzero(np.diff(walk))+1], 'obs parity',(ts[:4]-o)/MS)
t=r['cmd_t'];v=r['cmd']
a1=abs(np.diff(v,axis=0)).max(1)
for i in np.flatnonzero((t[1:]>o-1750*MS)&(t[1:]<o+480*MS)&(a1>0))+1:
 z=tx.searchsorted(t[i]);print((t[i]-o)/MS,(tx[z]-t[i])/1000, np.round(v[i],4))
def inputs(js,gs):
 j=rebuild.prior(r['send_ns'],ts,js,9*MS)
 k=rebuild.prior(r['raw_imu_send_ns'],ts,gs,18*MS)
 imu=r['raw_imu'][k]
 return pf.Inputs(imu[:,3:6],-direction(imu[:,6:10]),r['q'][j][:,order],r['dq'][j][:,order],u[ids-1][:,order,:6])
x=inputs(0,1)
truth=u[ids][:,order,:6]
sel=(ts>=o-1000*MS)&(ts<o-100*MS)
for lag in [0,1200,1390,1400,1425,1450,1470,1480,1485,1490,1495,1500,1550,2000,10500,11500]:
 for sync in ([True,False] if lag in [1450,1500] else [True]):
    ix=t.searchsorted(tx-lag*1000)-1
    req=v[ix]
    shaped=pc.smooth(req,sync)
    mode,fire=W.cycle(shaped)
    pred=pf.predict(x,walk,shaped[at],np.ones(len(ids),bool))
    score=policy.score((pred-truth)[sel])
    print(lag,int(sync),np.round((tx[np.flatnonzero(np.diff(mode))+1]-o)/MS,3),score['active_hits'],score['leg'],score['wheel'],np.sum(policy.matches(pred-truth)))
    if lag==1450 and sync:
        print([(round((ts[i]-o)/MS,2),int(walk[i]),np.round(shaped[at[i]],3).tolist(),round(float(np.abs(pred[i,:,:2]-truth[i,:,:2]).max()),6)) for i in np.flatnonzero(ts>o-1230*MS)[:8]])
