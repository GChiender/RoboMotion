from s2r_firstdiv.closed import *
x=prepare()
w=x.world
m=w.model
print('joint names', [m.joint(m.dof_jntid[i]).name for i in w.vi])
print('gear',m.actuator_gear[w.ai,0])
for tag,a in [('ctrlrange',m.actuator_ctrlrange[w.ai]),('act_gain',m.actuator_gainprm[w.ai,0]),('arm',m.dof_armature[w.vi]),('damp',m.dof_damping[w.vi]),('loss',m.dof_frictionloss[w.vi]),('limit',w.limit),('width',w.qi),('masses',m.body_mass)]:
 print(tag,a)
for s,k in zip(x.sg,np.flatnonzero(x.mode&~np.r_[True,x.mode[:-1]])):
 b=int(x.st[k]);cut=b-3*STEP
 seed,sig=construct(x,cut)
 prior_control=past(x.u,x.tx,cut)[-1]
 jj=int(past(x.jt,x.jt,cut)[-1]);gg=int(past(x.it,x.it,cut)[-1])
 j,g=age(b,jj,STEP),age(b,gg,STEP)
 h,t,u,p=step_local(w,seed,prior_control,x.z['shaped'][k:k+48:2],(j,g))
 full=np.empty((m.nv,m.nv))
 try:mj.mj_fullM(m,full,seed.qM)
 except TypeError:mj.mj_fullM(m,seed,full)
 print(s['clip'],np.diag(full)[w.vi],1/np.diag(np.linalg.inv(full))[w.vi])
 print('impulse',np.round(p[0,:12,0]-prior_control[:12,0],4))
 print('tq0',np.round(t[0],3))
 a=np.flatnonzero((x.jt>=cut)&(x.jt<cut+22*MS))
 print('leg sim/real velocity RMS',rms(h[43-j,26:38]),rms(x.j[a[-2],:12,1]))
 if s['clip']!='B02':continue
 print('ms simVel realVel simTau realTau qChangeReal qChangeSim for LF hip thigh calf')
 for i in a:
  n=int((x.jt[i]-cut)//STEP)
  print(round((x.jt[i]-b)/MS,2),np.round(np.c_[h[n,26:38:4],x.j[i,:12:4,1],t[n,:12:4],x.r['state'][i,x.perm,2][:12:4],x.j[i,:12:4,0]-seed.qpos[w.qi[:12:4]],h[n,10:22:4]-seed.qpos[w.qi[:12:4]]].ravel(),4))
