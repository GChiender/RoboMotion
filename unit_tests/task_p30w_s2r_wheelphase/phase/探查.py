from s2r_driveclock.recording import records,extract
from s2r_clock.edge import STATE,TARGET,eligible
from s2r_hipphase.source import HERE
from s2r_hipphase.gait_math import modes,rises,pairs,grid
import numpy as np,joint_response as jr
M=10**6
for job in records()[0]:
 key,on,off,r,a,perm,gaps,events=extract(*job)
 mt=r['raw_target_send_ns'];m=r['raw_target'][:,perm];jt=r['send_ns'];s=r['state'][:,perm]
 im=(m[:,12,4]==3)
 i=np.flatnonzero(im&(mt>=on))[0]
 changes=np.r_[np.zeros((1,16),bool),np.any(m[1:,:,:6]!=m[:-1,:,:6],axis=2)]
 q,alone=eligible(mt,changes)
 w=dict(joint_names=a['names'],state_fields=STATE,target_fields=TARGET,state=s,target=m,state_send_ns=jt,target_send_ns=mt)
 est=jr.estimate_response(w,dict(changes=[dict(joint=j,field='damping',send_ns=int(mt[i])) for j in a['names']]))['joints']
 print(key,s.shape,m.shape,round((mt[i]-on)/M,3),changes[i].sum(),q[i].sum(),alone[i].sum(),np.unique(s[:,:,5]),[z['real']['delay_ms'] if z['real']['status']=='estimated' else z['real']['status'][:3] for z in est])
 z=np.load(HERE/'复演'/key/'m00.npz')
 g=np.arange(on,off,5*M);v=z['history'];clock=a['t'][0]+np.arange(len(v))*500000;t=z['tick']
 st=np.flatnonzero((z['mit'][:,12,4]==3)&(t>=on))[0]
 print('simon',round((t[st]-on)/M,3))
 for name,ll,rr in [('uw',grid(mt,m[:,12:,1],g,4*M),grid(t,z['mit'][:,12:,1],g,10*M)),('vw',grid(jt,s[:,12:,1],g,4*M),grid(clock,v[:,38:],g,M)),('uth',grid(mt,m[:,4:8,0],g,4*M),grid(t,z['mit'][:,4:8,0],g,10*M)),('uc',grid(mt,m[:,8:12,0],g,4*M),grid(t,z['mit'][:,8:12,0],g,10*M))]:
  l,r=modes(ll),modes(rr)
  print(name, np.round(l.std(0),3),np.round(r.std(0),3))
  if key in ('右横移_001','右横移_002','左横移_003','左横移_005'):
   for j in range(4):
    thr=.6*l[:,j].std()
    x,y=[rises(b[:,j]-b[:,j].mean(),thr) for b in [l,r]]
    if pairs(x,y)[0] in ('ok','tail'):print(j,x,y)
