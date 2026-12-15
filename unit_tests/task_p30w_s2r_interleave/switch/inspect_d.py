from s2r_crossdepth.phase_run import split
from s2r_support.plant import base,AXES
import numpy as np,os
key,r,a,parts=split(None)
p=base.order(r['joint_names'],AXES)
t=a['t'][0]
print('cpus',os.sched_getaffinity(0),'order',p,'axes',AXES,'parts',parts)
print('r keys',r.keys())
print('a',a.keys(),'cmd',a['cmd'].keys())
for k in ['t','cmd']:
 if k=='t':print(k,a[k].shape,a[k][0],a[k][-1])
for k in ['cmd_board_ns','cmd']:
 x=a['cmd'][k];print(k,x.shape,x[:4])
for label,l,h in parts:
 j=slice(*r['send_ns'].searchsorted([l,h]))
 m=slice(*r['raw_target_send_ns'].searchsorted([l,h]))
 ii=slice(*a['cmd']['cmd_board_ns'].searchsorted([l,h]))
 print(label,'wheel',r['dq'][j][:,p[12:]].mean(axis=0),'m',r['raw_target'][m][:,p[12:]].mean(axis=0),'cmd',np.min(a['cmd']['cmd'][ii],axis=0),np.max(a['cmd']['cmd'][ii],axis=0))
