from pathlib import Path
import numpy as np,json,sys,csv
from s2r_initial import state as s,asym as a
from s2r_initial.state_eval import PREFIX
*args,d=map(Path,sys.argv[1:]);args=tuple(args)
f=json.loads((d/'双向拟合/frozen.json').read_text())['best']
equal=np.testing.assert_array_equal
close=lambda x,y:np.testing.assert_allclose(x,y,rtol=0,atol=1e-11)
def verify_model(r):
 m=r.world.model
 for j,nm in enumerate(r.actor.driver.walk.names):
  left=nm[:2] in ('FL','RL')
  idx=m.joint(nm).dofadr[0]
  assert idx==r.world.vi[j]
  if 'hip' in nm: k,arr=2,m.dof_armature
  elif 'foot' in nm:k,arr=4,m.dof_damping
  else:k,arr=0,m.dof_frictionloss
  close(arr[idx],f[k]+(1 if left else -1)*f[k+1])
def align(r,n,raw,b,seg,j,age):
 t=b['board'];i=t.searchsorted(b['edges'][j,0]+age*s.MS);cut=t[i]
 est,rx=s.history(raw,b,i)
 order=[list(raw['joint_names']).index(x) for x in b['axis_names']]
 ts=raw['state_board_ns']; ti=raw['imu_board_ns']; tm=raw['target_board_ns']
 e=est['times']
 actual=np.where(np.any(np.diff(raw['target'][:,:,:2],axis=0),axis=(1,2)))[0]+1
 changed=actual[tm[actual]<cut][-5:]
 equal(e,tm[changed])
 equal(est['history'],raw['state'][ts.searchsorted(e)-1][:,order,:2])
 equal(est['omega'],raw['imu'][ti.searchsorted(e)-2,3:6])
 equal(est['prior'],raw['target'][changed-1][:,order,:6])
 equal(est['prior'][1:],est['actual_mit'][:-1])
 equal(est['mit'],est['actual_mit'][-1])
 equal(est['state'],raw['state'][ts.searchsorted(cut)-1,order,:2])
 equal(est['imu'],raw['imu'][ti.searchsorted(cut)-1])
 assert max(est['last'])<cut and e[-1]<cut
 ticks=b['tick_ns'][b['fired']]
 before=ticks[ticks<cut][-5:]
 next_real=tm[actual[tm[actual]>=cut][0]]
 next_sim=ticks[ticks>=cut][0]
 delta=(e-before)/1e6
 info=dict(group=seg,age=age,phase_min=min(delta),phase_max=max(delta),next_real_minus_sim_ms=(next_real-next_sim)/1e6,
    state_age_min=min(e-ts[ts.searchsorted(e)-1])/1e6,imu_age_min=min(e-ti[ti.searchsorted(e)-2])/1e6)
 if age!=2000:return info
 temp=dict(raw)
 for k in ('imu','state','target'):
  temp[k]=raw[k].copy(); temp[k][raw[k+'_board_ns']>=cut]=np.nan
 poison,clock=s.history(temp,b,i)
 for k in est:equal(est[k],poison[k])
 old=np.load(d/'复验'/(seg+'_tuned.npz'))
 # Deliberately reuse a runner with stale simulated state and with changed model.
 a.change(r,a.ROOT)
 baseline,mit,vel,z=s.rollout(r,i,len(t),poison,'z',True,-.003)
 for key,v in [('sim',baseline),('sim_mit',mit),('driver',z['observations']),('speed',vel)]:equal(old[key],v)
 close(baseline[0,10:26],est['state'][:,0]);close(baseline[0,26:42],est['state'][:,1])
 close(baseline[0,7:10],est['imu'][3:6]);close(vel[0],[0,0,est['velocity'][2]])
 q=est['imu'][[9,6,7,8]];close(baseline[0,3:7],q/np.linalg.norm(q))
 a.change(r,f);verify_model(r)
 initial=s.install(r,i,poison,'z',True,-.003)
 equal(r.world.previous,est['mit'])
 close(r.data.time,r.epoch+.02*i)
 info.update(height=initial['start_h'],contacts=r.data.ncon,deepest_gap=min([v.dist for v in r.data.contact],default=0.))
 full=np.load(d/'双向复验'/(seg+'_full_seed.npz'))
 trial,mit,_,_=s.rollout(r,i,len(t),poison,'z',True,-.003)
 equal(trial,full['sim']);equal(mit,full['mit'])
 info.update(steps=len(trial),poison='same trajectory and MIT for both')
 print(info,flush=True)
 return info
rows=[]
for n in s.p.TRAIN+s.p.TEST:
 raw,b=s.source(args,n)
 r=s.runner(args,n)
 for j in range(len(b['edges'])):
  for age in PREFIX if n.startswith('D') else [1000,2000,3000]:
   rows.append(align(r,n,raw,b,n+'LR'[j] if n.startswith('D') else n,j,age))
with open(Path(__file__).with_name('prefix.csv'),'w') as stream:
 writer=csv.DictWriter(stream,fieldnames=[*rows[0],'height','contacts','deepest_gap','steps','poison'])
 writer.writeheader();writer.writerows(rows)
print(len(rows),'windows,',sum('steps' in r for r in rows),'poisoned prefixes, OK')
