from s2r_floorframe.policy import *
from s2r_contact.policy_forecast import Feed
from s2r_firstdiv import source as dst
r,parts=lateral()
sg=segments(r,parts)
a0=json.loads((HERE/'指令/方案.json').read_text())
start=a0['first_ns']
sensor=ref.rec.sim.prior.initial.prefix(r,start)
t=np.arange(start,sg[-1]['off']+400*MS,20*MS,dtype='i8')
template=ref.rec.sim.archive('CL2')[2]
a=dict(t=t,names=template['names'],params=template['params'],cmd=dict(cmd=r['cmd'],cmd_board_ns=r['cmd_t']))
stored=[]
act=Feed.action
def tap(self,*args,**kwargs):
    stored.append(args)
    return act(self,*args,**kwargs)
with patch.object(Feed,'action',tap):
    z,state,prev=ref.plant.predict('B02',sensor,a,set())
assert digest(z['history'],z['mit'])==a0['trace']
perm=ref.rec.order(r['joint_names'],a['names'])
tx,u=r['raw_target_send_ns'],r['raw_target'][:,perm,:6]
st=z['tick']
print(len(stored),st.shape,z['sensor'].shape,st[:4]-start,z['sensor'][:3])
print(perm,tuple(a['names'])==ref.AXES)
diff=(np.diff(prior.active(u),axis=0)!=0).any(1)
kk=np.flatnonzero(diff)+1
print('first',start,tx.searchsorted(start),[(i,(tx[i]-start)/1e6) for i in kk if abs(tx[i]-start)<70*MS])
anchor=kk[tx[kk].searchsorted(start)-1]+10
ix=anchor+np.arange(len(st))*5
_,fire=cycle(z['shaped'])
print('actual ticks',np.percentile((tx[ix]-st)/MS,[0,1,10,50,90,100]),anchor, len(kk))
print('diff events',np.sum(fire!=diff[ix-1]),'diff kd',np.sum(z['walk']!=(u[ix,12,4]==3)),fire.sum(),diff[ix-1].sum())
print('mismatch',np.flatnonzero(fire!=diff[ix-1])[:10])
print('samples',[(t-st[0])/MS for t in tx[ix[:2]]])
print('held',len(stored),[np.shape(x) for x in stored[0]])
print('ages',[(k, np.percentile((f-r[k][r[k].searchsorted(f)-1])/MS,[0,25,50,75,100])) for k in ['send_ns','raw_imu_send_ns'] for f in [st[fire],tx[ix[fire]]]])
print('gaps',[(k,np.diff(r[k][(r[k]>start-100*MS)&(r[k]<st[-1])]).max()/MS) for k in ['send_ns','raw_imu_send_ns','raw_target_send_ns']])
print('q',u[ix[0],:4,:],z['mit'][0,:4,:])
print('walk',[(s['clip'],int(s['start']),tx.searchsorted(s['start'])%5) for s in sg])
