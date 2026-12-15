from pathlib import Path
import json, os, sys, numpy as np
old=Path(os.environ['old'])
sys.path.insert(0,str(old.parent/'训练数据/历史回放'))
import history
sources=['joint/joint_state_20261210_'+m+'.log' for m in ('133457','133512')]
parts=[history.convert(history.read_one(old/'j056.tar.zst',m)) for m in sources]
data={k:np.concatenate([part[k] for part in parts]) for k in parts[0] if k not in ('joint_names','source_sha256','sequence_start')}
t=data['send_ns']; dt=np.diff(t)
assert (dt>0).all() and dt.max()<4000000 and not data['err_num'].any() and (data['state_num']==4096).all()
data.update(sequence_start=np.arange(len(t))==0,joint_names=parts[0]['joint_names'],source_sha256=np.array([p['source_sha256'] for p in parts]),source_member=np.array(sources),source_start=np.array([0,len(parts[0]['send_ns'])]))
q=data['q'];dq=data['dq']
assert np.max(abs(np.diff(q,axis=0)))<.011
pmu=[]
for line in history.read_one(old/'p.tar.zst','pmu/pmu_battery_20261210_133457.log').splitlines()[1:]:
 row=dict(a.split('=',1) for a in line.decode().split())
 if t[0]<=int(row['data.sample_time_ns'])<=t[-1]:
  pmu.append([json.loads(row['data.'+k]) for k in ('sample_time_ns','send_time_ns','present','stale','has_error','pack_voltage_v','pack_current_a','soc_percent')])
for i,key in enumerate(('sample_ns','send_ns','present','stale','has_error','voltage_v','current_a','soc_pct')):
 data['pmu_'+key]=np.asarray([p[i] for p in pmu])
print(len(t),dt.max(),dt.mean(),np.ptp(q,axis=0),abs(dq).max(axis=0),len(pmu),data['pmu_voltage_v'][:,0].min(),data['pmu_voltage_v'][:,0].max(),data['pmu_stale'].sum(),data['pmu_has_error'].sum())
print("wheel",q[5250,3::4]-q[4950,3::4], "rate consistency",np.sum(dt[4950:5250,None]*dq[4950:5250,3::4]/1e9,axis=0))
np.savez_compressed('P30W_motion_13029.npz',**data)
with np.load('P30W_motion_13029.npz',allow_pickle=False) as z:
 assert all(np.array_equal(z[k],v) for k,v in data.items())
