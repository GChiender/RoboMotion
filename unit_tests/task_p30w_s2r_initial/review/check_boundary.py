from pathlib import Path
import sys,numpy as np
from s2r_initial import state as s
from s2r_initial.state_eval import PREFIX
*args,d=map(Path,sys.argv[1:]);args=tuple(args)
for n in s.p.TRAIN+s.p.TEST:
 r,b=s.source(args,n)
 rows=[]
 for edge in b['edges']:
  for ms in PREFIX if n.startswith('D') else [1000,2000,3000]:
   i=b['board'].searchsorted(edge[0]+ms*s.MS)
   t=b['board'][i];past=[];future=[]
   for k in s.STREAMS:
    idx=r[k+'_board_ns'].searchsorted(t);host=r[k+'_host_mono_ns']
    past.append(host[idx-1]);future.append(host[idx])
   history=s.cut(r,t)
   clipped=s.cut({k:v[:len(v)] for k,v in history.items()},t)
   for key in history:np.testing.assert_array_equal(history[key],clipped[key])
   bad=dict(r)
   bad['imu_board_ns']=r['imu_board_ns'].copy()
   bad['imu_board_ns'][-1]=bad['imu_board_ns'][-2]
   assert bad['imu_board_ns'][-1]>t
   try:s.cut(bad,t)
   except ValueError as e:assert str(e)=='time'
   else:raise AssertionError('unexpected')
   rows.append([(max(past)-min(future))/1e6,(max(past)-future[0])/1e6])
 z=np.array(rows)
 print(n,'count',len(rows),'late over first future packet',np.sum(z[:,0]>0),'max ms',max(z[:,0]),'late over next state',np.sum(z[:,1]>0),'max ms',max(z[:,1]))
print('strict cutoff arrays equal for all windows, duplicate timestamp at EOF raises for all windows')
