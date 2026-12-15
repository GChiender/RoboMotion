from s2r_async.clock_tools import *
from collections import Counter
import numpy as np
out=Path(sys.argv[1])
sums=json.loads((out/'旧轮来源.json').read_text())
for k,h in sums.items():
    p=out.parent/k
    spec=json.loads((p.parent/'hashes.json').read_text())
    assert digest(p)==h
    assert spec.get(str(p))==h or any(isinstance(m,dict) and m.get(k)==h for m in spec.values())
    print(k,"verified")
z=read(out/'逐对预算.csv');f=read(out/'逐帧时钟.csv')
assert len(z)==5301
assert sum(int(r['age'])==sum(int(r[k]) for k in 'camera_join capture transfer schedule decode_wait read_decode peer_tail gpu_wait first_both finish'.split()) for r in z)==5301
print('paired',len(z),'strict', sum(int(r['prior_strict']) and not r['bad'] for r in z))
assert sum(int(r['shortfall'])>0 for r in z[1:])==5300
assert sum(int(r['older_gyro_adequate'])==0 for r in z[:-1])==1268
assert sum(int(r['rx_skew'])<0 for r in z)==38
print('near delta ids',Counter(int(a['near'])-int(b['near'])for a,b in zip(f[:-2:2],f[1:-2:2])))
print('causal delta ids',Counter(int(a['left'])-int(b['left'])for a,b in zip(f[:-2:2],f[1:-2:2])))
print('absolute increments',np.percentile([abs(float(r['reported_gyro_increment_deg'])) for r in z if r['region']=='main'],[50,95,100]))
print('prior contradicted',[(r['camera'],r['seq'])for r in f if r['strict']=='0' and r['status']=='matched'])
print('old sha distinct',len(set(r['sha256'] for r in read(out/'原片.csv'))))
