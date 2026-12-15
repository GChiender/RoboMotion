from s2r_blind.rear_roll import *
w=p.s.world().world
d=mj.MjData(w.model)
for k in ['D2L','D2R','CL3','CR2']:
 z=np.load(OLD/'review'/(k+'_given.npz'));meas=dict(np.load(OLD/'review'/(k+'_measured.npz')))
 axes=list(z['axes']);par=z['par']
 B,S=g.rotate(par[:2]),g.rotate(par[4:])
 print(k)
 for stamp in meas['state_ns']:
  if not (19*NS<stamp<81*NS):continue
  imu,x=obs(meas,stamp,B,S)
  d.qpos[3:7]=imu[:4];d.qpos[w.qi]=x[:,0];d.qvel[3:6]=imu[4:];d.qvel[w.vi]=x[:,1]
  mj.mj_fwdPosition(w.model,d);v,h,ids=g.contact(w.model,d,axes)
  c=z['a54_given_normal'] if False else z['a54_given_loads'][int(stamp//STEP),:,0]
  print('%5.2f'%(stamp/NS), np.round((h-h.min())*1000,1), np.round(c,0), np.round(x[14:,1],2))
