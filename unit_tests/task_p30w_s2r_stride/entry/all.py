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
for query in [tx,nom]:
 ix=t.searchsorted(query-1450000)-1
 for mask in [np.zeros(len(query),bool),nom==o+PHASE-1500*MS,(nom==o+PHASE-1500*MS)|(nom==o+PHASE-900*MS),((nom-o-PHASE+1500*MS)%(600*MS)==0)&(nom<o),(nom-o-PHASE+1500*MS)%(600*MS)==0]:
    z=ix.copy()
    z[mask]=t.searchsorted(query[mask]-2000000)-1
    sh=pc.smooth(v[z],True);md,fire=W.cycle(sh)
    pred=pf.predict(x,walk,sh[at],np.ones(len(ids),bool))
    hits=policy.matches(pred-truth)
    print('changed',(np.round((tx[(v[z]!=v[ix]).any(axis=1)]-o)/MS,3)))
    print('prefix',hits[sel].sum(),'evaluation',len(ts[ts>=o]),hits[ts>=o].sum(),'first',np.round((ts[~hits&(ts>=o)][:4]-o)/MS,2))
