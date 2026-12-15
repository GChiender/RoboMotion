from s2r_rebound.real_source import *
for key,r,a,p,rows,_ in cases():
 for n,row in rows:
  t=r['raw_target_send_ns'];m=r['raw_target'][:,p]
  i,j=t.searchsorted([int(row['start_ns']),int(row['leave_ns'])])
  idx=np.flatnonzero(np.any(np.diff(m[i:j,:,:2],axis=0),axis=(1,2)))+i+1
  tt=t[idx];times=a['t'][0]+1_500_000+np.arange(len(a['t'])*2)*10*M
  nominal=times[np.rint((tt-times[0])/(10*M)).astype(int)]
  def dt(ns,skip=0):
   s=r[ns];return np.round(np.percentile((tt-s[s.searchsorted(tt)-1-skip])/1e6,[0,5,50,95,100]),3)
  print(n,len(tt),'tick',np.round(np.percentile((tt-nominal)/1e6,[0,50,100]),3),'state',dt('send_ns'),'imu',dt('raw_imu_send_ns',1))
