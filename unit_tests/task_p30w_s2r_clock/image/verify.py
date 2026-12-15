"""Read-only alternate implementation using SciPy first-degree splines and their antiderivative."""
import csv,json,sys,hashlib
from pathlib import Path
import numpy as np
from scipy.interpolate import make_interp_spline

out=Path(sys.argv[1])
prior=out.parent/'转向回环01'
lab=out.parents[3]
tag=out.parents[1].name
raw=lab/'P30W_运动采集'/tag/'同步影像'
imu=lab/'P30W_动作整理'/tag/'主操作段_原频率.npz'
expect='64d853cbedd4a6df30ffe4a471b8c274bb1f5fbde82097ab5980b1e7dd762d6a'
def h(p):
    with p.open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def read(p):
    with p.open() as fp:return list(csv.DictReader(fp))
def arr(rows,key,dtype=float):return np.array([r[key] for r in rows],dtype=dtype)
def err(a,b):np.testing.assert_allclose(a,b,atol=2.e-9,rtol=0.)
lock=json.loads((out/'D1冻结.json').read_text())
assert expect==lock['sha256']==hashlib.sha256(json.dumps(lock['data'],sort_keys=True).encode()).hexdigest()
assert all(h(out/'D1'/name)==v for name,v in lock['data']['tables'].items())
assert all(h(p)==lock['data']['source']['code'][p.name] for p in
           [Path(__file__).with_name('plan.md'),Path('Tools/p30w_motion/s2r_clock/image.py'),Path('Tools/p30w_motion/s2r_clock/image_run.py')])
assert h(imu)==lock['data']['source']['gyro']
assert h(prior/'视觉锁定.json')==lock['data']['source']['optical']
ref=json.loads((prior/'视觉锁定.json').read_text())
for name,v in ref['files'].items():assert h(prior/name)==v
with np.load(imu) as z:
    t=z['imu_board_ns']
    w=z['imu'][:,5]*180/np.pi
    assert len(w)==11553 and z['imu_fields'][5]=='wz'
gyro=make_interp_spline((t-t[0])*1e-9,w,k=1)
phase=gyro.antiderivative()
def pos(x):return phase((x-t[0])*1e-9)
grid=np.arange(-150,151)
shifts=grid[:,None]*1_000_000
counts=0;scans=0
last_gyro=-1
for split in ['D1','D2']:
    p=out/split
    meta=json.loads((p/'摘要.json').read_text())
    assert meta['first_gyro']>last_gyro
    last_gyro=meta['last_gyro']
    assert t[meta['first_gyro']]==meta['gyro_begin_ns'] and t[last_gyro]==meta['gyro_end_ns']
    rows=read(p/'逐帧.csv')
    profiles=read(p/'曲线.csv')
    windows=read(p/'分窗.csv')
    losses=[]
    for cam in ['video0','video2']:
        r=[v for v in rows if v['camera']==cam]
        orig=read(prior/(cam+'.csv'))
        idx=arr(r,'seq',np.int64)
        camrows=[]
        for chunk in sorted((raw/cam).glob('000000[1-9].jsonl')):
            camrows.extend(json.loads(line) for line in chunk.read_text().splitlines())
        assert len(camrows)==len(orig)==5301
        ts=arr(camrows,'board_unix_ns',np.int64)
        camt=arr(camrows,'v4l2_mono_ns',np.int64)
        assert np.array_equal(ts,camt+arr(camrows,'clock_offset_ns',np.int64))
        tq=arr(camrows,'board_dequeue_mono_ns',np.int64)+ts-camt
        a,b=ts[idx-1],ts[idx]
        assert np.array_equal(a,arr(r,'start_ns',np.int64)) and np.array_equal(b,arr(r,'end_ns',np.int64))
        assert np.array_equal(arr(camrows,'host_rx_mono_ns',np.int64)[idx],arr(r,'host_rx_mono_ns',np.int64))
        assert np.min(a)-150_000_000>meta['gyro_begin_ns'] and np.max(b)+150_000_000<meta['gyro_end_ns']
        scale=float(next(v for v in read(prior/'纯视觉长转.csv') if v['event']=='1' and v['camera']==cam)['px_per_turn'])
        dx=arr(orig,'dx')[idx]
        obs=dx/scale*360
        err(obs,arr(r,'visual_deg'))
        err(pos(tq[idx])-pos(tq[idx-1]),arr(r,'dequeue_deg'))
        ps=pos(b+shifts)-pos(a+shifts)
        err(ps[150],arr(r,'zero_deg'))
        err(ps[161],arr(r,'locked_deg'))
        err(gyro((b-t[0])*1e-9)*(b-a)*1e-9,arr(r,'end_deg'))
        region=arr(r,'region',str)
        # Reconstruct edge coverage from the immutable image-only boundaries.
        found=[v for v in read(prior/'纯视觉长转.csv') if v['camera']==cam]
        k=0 if split=='D1' else 2
        edges=[int(v[y]) for v in found[k:k+2] for y in ['first','last']]
        expected=np.array(['left_start','left_stop','right_start','right_stop'])
        z=np.abs((idx-.5)[:,None]-edges)
        edge=np.any(z<=7,axis=1)
        assert np.array_equal(region[edge],expected[z[edge].argmin(axis=1)])
        assert np.array_equal(edge,np.isin(region,expected))
        losses.append((ps[:,edge]-obs[edge])**2)
        for rec in [v for v in windows if v['camera']==cam]:
            tag=rec['region']
            ok={'edge':edge,'body':np.char.endswith(region,'_body'),'all':np.ones(len(r),bool)}.get(tag,region==tag)
            curve=np.sqrt(np.mean((ps[:,ok]-obs[ok])**2,axis=1))
            samples=[v for v in profiles if v['camera']==cam and v['region']==tag]
            assert int(rec['n'])==sum(ok) and np.array_equal(arr(samples,'dt_ms',int),grid)
            err(curve,arr(samples,'rmse_deg'))
            err(curve[[150,161]],[float(rec['zero_rmse_deg']),float(rec['locked_rmse_deg'])])
            assert int(rec['profile_min_ms'])==grid[curve.argmin()] and int(rec['locked_ms'])==11
            if split=='D1' and tag=='edge':assert grid[curve.argmin()]==11
            scans+=len(curve)
        counts+=len(idx)
    avg=np.sqrt(np.concatenate(losses,axis=1).mean(axis=1))
    print(split,'joint RMSE at zero, +11 ms, best diagnostic',avg[150],avg[161],grid[np.argmin(avg)],'D1 fit only')
    if split=='D1':assert grid[np.argmin(avg)]==11
    worse=[v['camera']+'_'+v['region'] for v in windows if v['region'] in set(expected) and float(v['lift'])<0]
    print(split,'counterexamples',worse)
    assert meta['improved_every_edge']==(not worse)
    assert len(worse)==(1 if split=='D1' else 3)
    zero=[v for v in windows if v['region']=='edge' and v['camera']=='video0'][0]
    two=[v for v in windows if v['region']=='edge' and v['camera']=='video2'][0]
    dt=meta['image_stamp_diff_ms'][1]
    print(split,'median image stamp + relative sensitivity span',dt+int(zero['profile_105_lo'])-int(two['profile_105_hi']),
          dt+int(zero['profile_105_hi'])-int(two['profile_105_lo']))
assert counts==952 and scans==12040
extra=read(out/'理想错位对照.csv')
assert len(extra)==70 and all(x['synthetic_additional_ms']==x['gyro_recovery_ms'] for x in extra)
print('PASS',counts,'frame intervals',scans,'lag RMSE values',len(extra),'synthetic diagnostics')
