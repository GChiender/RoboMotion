from s2r_support.plant import *
from s2r_gapstudy.motion_run import LAG
from s2r_support.short import counter
for k in PROBES:
 r,c=source(k);a=dict(c,t=c['t'][:200]);t=a['t'][0];print(k,t,AXES,LAG,flush=True)
 for field in ['send_ns','raw_target_send_ns','raw_imu_send_ns']:
  clock=r[field];j=slice(*clock.searchsorted([t-20*MS,t+4000*MS]))
  print(field,len(clock[j]),np.diff(clock[j]).max(),counter(r['raw_target'][j]) if 'target' in field else '',flush=True)
 z,state,s=predict('D1' if k.startswith('D') else k,r,a,{0})
 m=state['world'].model
 x=m.body('base_link')
 print(float(m.body_mass.sum()),x.mass,x.ipos,x.inertia,m.body_sameframe[x.id],state[0].qpos[:7],real.fingerprint(z['history']),flush=True)
 print([m.body(i).name for i in range(m.nbody)],flush=True)
