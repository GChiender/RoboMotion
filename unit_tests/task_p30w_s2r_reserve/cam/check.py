"""Independent numerical validation, no production imports."""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

from scipy.interpolate import make_interp_spline


root = Path(sys.argv[1])
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def rms(x):
    return math.sqrt(math.fsum(i*i for i in x)/len(x))


assert digest(root/'冻结.json') == '0485d0cb704fe0f47171212f92b069853b7c3c878588111fa76377231541cadf'
header = json.loads((root/'冻结.json').read_text())
assert header['train'] == ['D1'] and header['primary'] == 'clock'
assert digest(root/'模型.csv') == header['hashes']['模型.csv']
delays = {r['camera']: float(r['delay_ms'])*.001 for r in rows(root/'模型.csv')
          if r['method']=='clock' and r['part']=='all'}
seen=set()
for part,n in [('开发',450),('复验',983)]:
    folder=root/part
    intervals=rows(folder/'帧间.csv')
    hashes={r['sha_'+p] for r in intervals for p in ['begin','end']}
    assert len(hashes)==n and not hashes & seen
    seen.update(hashes)
    assert all((r['event']=='D1')==(part=='开发') for r in intervals)
    imu=rows(folder/'三轴.csv')
    curves={}
    for e in {r['event'] for r in intervals}:
        seg=[r for r in imu if r['event']==e]
        ns=int(seg[0]['board_ns'])
        t=[(int(r['board_ns'])-ns)*1.e-9 for r in seg]
        z=[math.degrees(float(r['wz'])) for r in seg]
        curves[e]=ns,make_interp_spline(t,z,k=1).antiderivative()
    series=[r for r in rows(folder/'逐帧.csv') if r['method']=='clock' and r['region']=='all']
    assert len(series)==len(intervals)
    key=lambda r:(r['event'],r['camera'],r['seq'])
    index={key(r):r for r in intervals}
    assert len(index)==len(intervals)
    errors={}
    for r in series:
        f=index.pop(key(r))
        if r['valid']!='1':
            assert key(r)==('D2','video2','4902') and int(r['points'])==6
            continue
        ns,fn=curves[r['event']]
        def angle(dt):
            edges=[(int(f[k+'_ns'])-ns)*1.e-9+dt for k in ['begin','end']]
            a,b=fn(edges,extrapolate=False)
            return b-a
        y=float(r['z_deg'])
        locked,own=angle(.011),angle(delays[r['camera']])
        assert abs(locked-float(r['locked_z']))<1.e-7 and abs(own-float(r['imu_z']))<1.e-7
        errors[key(r)]=(float(f['dx_prior'])-locked,y-locked,y-own)
    assert not index
    for rec in rows(folder/'对照.csv'):
        if (rec['camera'],rec['method'],rec['region'])!=('both','clock','all'): continue
        values=[v for k,v in errors.items() if k[0].startswith(rec['event'])]
        assert len(values)==int(rec['n'])
        for col,x in zip(['prior_rmse','common_rmse','own_rmse'],zip(*values)):
            assert abs(rms(x)-float(rec[col]))<1.e-7
        print(rec['event'],len(values),*[round(rms(x),6) for x in zip(*values)])
assert len(seen)==1433
assert all(abs(float(r['z_error_deg']))<1.e-7 for r in rows(root/'平移反例.csv') if float(r['translation_m'])==0)
print('OK')
