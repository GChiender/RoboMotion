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
def test(ix):
 sh=pc.smooth(v[ix],True);md,fire=W.cycle(sh)
 pred=pf.predict(x,walk,sh[at],np.ones(len(ids),bool))
 err=abs(rebuild.active(pred-truth))
 hits=policy.matches(pred-truth)
 return int(hits[sel].sum()),int(hits.sum()),np.round((tx[np.flatnonzero(np.diff(md))+1]-o)/MS,2),np.round((ts[np.flatnonzero(~hits)[:5]]-o)/MS,1),err[sel].max(),np.abs(err).max()
nom=o+np.rint((tx-o-PHASE)/(10*MS)).astype(int)*10*MS+PHASE
for query in [tx,nom]:
 print('---')
 ix=t.searchsorted(query-1450*1000)-1
 for ms in [[],[-1500],[-1500,-900],[-1500,-900,-300],[-1500,-900,-300,-360],[-1500,-360,-300]]:
    z=ix.copy()
    for m1 in ms:
       j=tx.searchsorted(o+m1*MS);z[j]=ix[j-1]
    print(ms,test(z))
 print('fixed guards')
 cuts=np.unique(query-t[t.searchsorted(query)-1])
 for ns in cuts[(cuts>1350000)&(cuts<1500000)]:
    if np.array_equal(v[t.searchsorted(query-ns)-1],v[t.searchsorted(query-ns-1+2)-1]):continue
    z=t.searchsorted(query-ns)-1
    print(ns,test(z))
