"""Check trial arithmetic independently against shorter intervals and raw board counts."""
from pathlib import Path
from collections import Counter
import csv,math,json,hashlib,sys
here=Path(__file__).resolve().parent
data=here/'正式'
def read(n):
    with (data/(n+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def equal(x,y):assert math.isclose(float(x),float(y),abs_tol=1e-10,rel_tol=1e-11),(x,y)
def tag(r):return r['clip'],r['mode'],int(r['offset_mm'])
def verify():
    meta=json.loads((data/'来源.json').read_text())
    assert meta['device']=='P30W-C0-HW0D3' and not meta['independent'] and not meta['device_control']
    src=here.parents[2]/'Tools/p30w_motion/s2r_rate'
    for f,h in meta['src'].items():assert sha((here if f=='plan.md' else src)/f)==h,f
    inputs={v['clip']:v for v in meta['clips']}
    expected={(k,m,dx) for k in ('C184','D7','D9') for m in ('measured','policy','locked')
                for dx in (-30,-20,-10,-5,0,5,10,20,30) if m!='locked' or dx}
    runs=read('试验')
    trials={tag(v):v for v in runs}
    assert len(runs)==len(trials)==78 and set(trials)==expected
    assert len(set(v['state_sha'] for v in runs))==78
    for (k,m,d),v in trials.items():
        assert float(v['z_residual_N'])<1e-8 and int(v['steps'])==8000
        assert (inputs[k]['joint'],inputs[k]['imu'])==(2000,800)
        if m=='locked':assert v['control_sha']==trials[k,'policy',0]['control_sha']
        if m=='measured':assert v['control_sha']==inputs[k]['applied_sha']
    bins=read('百毫秒')
    stats=read('分窗')
    axes=read('逐轴')
    assert (len(stats),len(bins),len(axes))==(312,3120,4992)
    for s in stats:
        key=tag(s)
        use=[b for b in bins if tag(b)==key and int(b['end_ms'])<=int(s['ms'])]
        assert [int(b['start_ms']) for b in use]==list(range(0,int(s['ms']),100))
        equal(max(float(b['peak']) for b in use),s['peak'])
        for col,n,q in [('tilt_deg','imu','n'),('gyro','imu','n'),('leg','joints','joint'),('rear','joints','joint')]:
            size=sum(int(b[n]) for b in use)
            assert size==int(s[q])
            equal(math.sqrt(sum(float(b[col])**2*int(b[n]) for b in use)/size),s[col])
        err=[float(a['rmse']) for a in axes if tag(a)==key and a['ms']==s['ms']]
        assert len(err)==16
        for name,group in [('leg',err[:12]),('wheel',err[12:]),('rear',err[14:])]:
            equal(s[name],math.sqrt(sum(v*v for v in group)/len(group)))
        if s['ms']=='4000':assert (float(s['peak'])>15)==bool(trials[key]['first15_ms'])
    static=read('静力')
    assert len(static)==108 and all(float(r['min_normal'])>0 and int(r['invalid_frames'])==0 for r in static)
    for k in inputs:
        for geom in ('centre','edge'):
            for torque in ('PD','effort'):
                g=[r for r in static if (r['clip'],r['torque'],r['contact'])==(k,torque,geom)]
                assert len(g)==9 and sum(r['best']=='True' for r in g)==1
                assert min(g,key=lambda r:float(r['error']))['best']=='True'
    print('MATCH 78 runs, 312 windows, 3120 bins, 4992 axes, 108 static proxies')
if __name__=='__main__':verify()
