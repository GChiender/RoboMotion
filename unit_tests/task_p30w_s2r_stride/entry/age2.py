from pathlib import Path
from s2r_stride.stride import *
from s2r_sweep.seeded import direction
from s2r_contact import policy_clock as pc,policy
from s2r_cycle import policy_rebuild as rebuild
from s2r_cycle.reclock import PHASE
pc.WORK=Path(__file__).parent
k,r,a,_=next(free.source(CHECK))
o=int(a['t'][0]);order=[list(r['joint_names']).index(n) for n in a['names']]
tt=r['raw_target_send_ns'];u=r['raw_target'];j0,j1=tt.searchsorted([o-2200*MS,a["t"][-1]])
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
def inputs(js,gs):
 j=rebuild.prior(r['send_ns'],ts,js,9*MS)
 k=rebuild.prior(r['raw_imu_send_ns'],ts,gs,18*MS)
 imu=r['raw_imu'][k]
 return pf.Inputs(imu[:,3:6],-direction(imu[:,6:10]),r['q'][j][:,order],r['dq'][j][:,order],u[ids-1][:,order,:6])
x=inputs(0,1)
truth=u[ids][:,order,:6]
sel=(ts>=o-1000*MS)&(ts<o-100*MS)
def test(ix):
 sh=pc.smooth(v[ix],True);md,fire=W.cycle(sh)
 pred=pf.predict(x,walk,sh[at],np.ones(len(ids),bool))
 err=abs(rebuild.active(pred-truth))
 hits=policy.matches(pred-truth)
 return int(hits[sel].sum()),int(hits.sum()),np.round((tx[np.flatnonzero(np.diff(md))+1]-o)/MS,2),np.round((ts[np.flatnonzero(~hits)[:5]]-o)/MS,1),err[sel].max(),np.abs(err).max()
nom=o+np.rint((tx-o-PHASE)/(10*MS)).astype(int)*10*MS+PHASE
ix=t.searchsorted(tx-1450000)-1
mask=(nom-o-PHASE+1500*MS)%(600*MS)==0
ix[mask]=t.searchsorted(tx[mask]-2000000)-1
sh=pc.smooth(v[ix],True)
j=np.where(ts>=o+5000*MS)[0][0]
a1=(ts-r['send_ns'][r['send_ns'].searchsorted(ts)-1])/MS
k1=np.argsort(a1)[:15]
print(np.percentile(a1,[0,1,50,99,100]),list(zip((ts[k1]-o)/MS,a1[k1])))
print('idx',j,a1[j]);print('mode count',rebuild.Driver().walk._length,rebuild.Driver().stand._length)
for h in [j, np.where(ts>=o+51000*MS)[0][0]]:print((ts[h]-o)/MS,a1[h],(ts[h]-r["raw_imu_send_ns"][r["raw_imu_send_ns"].searchsorted(ts[h])-2])/MS)
xx=pf.Inputs(*(a.copy() for a in x))
for a1,b1 in zip(xx,inputs(1,1)):a1[[j,h]]=b1[[j,h]]
pred=pf.predict(xx,walk,sh[at],np.ones(len(ids),bool))
print('fail',(ts[~policy.matches(pred-truth)]-o)/MS)
