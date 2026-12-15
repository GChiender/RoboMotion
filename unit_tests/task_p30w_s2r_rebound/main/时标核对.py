from s2r_driveclock import recording as rec
import numpy as np
for job in rec.records()[0]:
 k,on,off,r,a,perm,gaps,events=rec.extract(*job)
 mt=r['raw_target_send_ns'];m=r['raw_target'][:,perm,:6];c=r['cmd'];ct=r['cmd_t']
 u=np.searchsorted(ct,off);i=np.where(((m[:,-4:,4]==5).all(axis=1))&(mt>=off))[0]
 if len(i):
  i=i[0]
  print(k,'last',c[u-1],'max',np.max(abs(c[ct<off,:]),axis=0),'ms',(mt[i]-off)/1e6,'kp/kd',m[i,:12,3:5:1][::4].tolist(),'step',np.max(abs(m[i,:12,0]-m[i-1,:12,0])),'prev',m[i-1,-4:,1], 'coast',c[u-4:u+1].tolist(),flush=True)
