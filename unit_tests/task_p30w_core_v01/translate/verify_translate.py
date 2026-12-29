"""Verify stored B replay and rederive errors without the controller."""
from pathlib import Path
import json
import hashlib
import numpy as np
import sys

root = Path(sys.argv[1])
m = json.loads((root/'metrics.json').read_text())
assert len(m['rows']) == 8
for path,sha in m['versions'].items():
    src=Path(__file__).resolve().parents[3]/'Tools/p30w_motion/core_v01'/path
    assert hashlib.sha256(src.read_bytes()).hexdigest() == sha
for key, row in m['rows'].items():
    path=root/(key+'.npz')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
    a=dict(np.load(path,allow_pickle=False))
    ticks=a['board_ns']
    for k in ('imu_ns','state_ns','target_ns','cmd_ns'):
        assert np.all(ticks>=a[k])
    assert np.all(np.diff(ticks)==20_000_000)
    s=a['state']
    x=a['sim']
    np.testing.assert_array_equal(x[0,10:26],s[0,:,0])
    np.testing.assert_array_equal(x[0,26:],s[0,:,1])
    scaled=np.column_stack([a['cmd'][:,0]*np.where(a['cmd'][:,0]>=0,1,.7),a['cmd'][:,1]*.4,a['cmd'][:,2]*1.3])
    np.testing.assert_allclose(a['scaled'],scaled)
    np.testing.assert_allclose(a['u'][:,1],np.clip(scaled[:,1],-.30,.30))
    err=np.c_[x[:,10:22]-s[:,:12,0],x[:,38:42]-s[:,12:,1]]
    np.testing.assert_allclose(np.linalg.norm(err,axis=0)/np.sqrt(len(ticks)),row['per_axis'])
    print(key,len(ticks),row['signed_mean'],row['post_release_tail_speed_sim'],
          [len(row['quality'][k]['over20_ns']) for k in ('imu','state','target')],row['max_sim_lean_deg'])
print(sum(row['ticks'] for row in m['rows'].values()),'20ms aligned samples, overlaps permitted')
