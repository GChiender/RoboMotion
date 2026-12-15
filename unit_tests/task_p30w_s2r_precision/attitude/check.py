"""Validate the stored outputs before packaging and expose the per-session sensitivity."""
from pathlib import Path
import sys
import numpy as np
from s2r_precision.attitude_observe import c,design

out=Path(sys.argv[1])
for k in ('C','D'):
    rows=[w for w in c.read(out/'开发/姿态.csv') if w['pose'].startswith(k)]
    rec=np.array([[float(w['qx']),float(w['qy'])] for w in rows]).ravel()
    y=[float(w['yaw_deg'])for w in rows]
    X=design(y,[k]*len(y))
    X=X[:,[0,1,2,3]if k=='C' else [0,1,4,5]]
    print(k,len(y),np.linalg.cond(X),np.linalg.lstsq(X,rec,rcond=None)[0])
for phase,n,count in [('开发',169,52),('复验',161,46)]:
    rows=c.read(out/phase/'轨迹.csv')
    assert len(c.read(out/phase/'静止窗.csv'))==count
    assert sum(int(w['n'])for w in rows)==n
    for item in rows:
        p=out/phase/item['file']
        assert c.sha(p)==item['sha256']
        with np.load(p) as f:
            assert np.all(f['cutoff']<f['start'][:,None])
            assert np.isfinite(f['mit']).all() and np.isfinite(f['sim']).all()
            assert f['sim'].shape[1:]==(6,11,42)
    for row in c.read(out/phase/'指标.csv'):
        for h,key in ((20,'all20'),(100,'v100'),(200,'v200')):
            sample=[w for w in c.read(out/'分向逐轴.csv') if w['source']==row['source'] and
                w['model']==row['model'] and int(w['horizon_ms'])==h and 'foot' in w['axis']]
            assert len(sample)==(8 if row['source'].startswith('D') else 4)
            e=np.average([float(w['rmse'])**2 for w in sample],weights=[int(w['n'])for w in sample])**.5
            np.testing.assert_allclose(e,float(row[key]),atol=1e-10)
assert '1980 identical' in (out/'截断复算.txt').read_text()
assert len(c.read(out/'分向逐轴.csv'))==2736
assert max(float(w['approximation_deg']) for w in c.read(out/'坐标核验.csv'))<.000032
print('330 x 6 predictions, 98 stationary windows, 2736 rows checked')
