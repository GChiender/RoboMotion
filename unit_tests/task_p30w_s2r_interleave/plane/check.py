"""Recheck the historical split, static regression and trajectory arithmetic."""
from pathlib import Path
import numpy as np
import hashlib,csv,json,math
here=Path(__file__).resolve().parent
data=here/'正式'
def rows(label):
    with (data/(label+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def eq(x,y):assert math.isclose(float(x),float(y),abs_tol=1e-10,rel_tol=1e-9),(x,y)
def keys(x):return x['clip'],x['mode'],x['change'],x['reseat']
def axes(summary,rs):
    assert len(rs)==len(set(r['axis'] for r in rs))==16
    err=np.array([float(r['rmse']) for r in rs])
    for k,s in [('leg',err[:12]),('wheel',err[12:]),('rear',err[14:])]:
        eq(summary[k],np.sqrt(np.mean(s*s)))
def check():
    assert __debug__
    info=json.loads((data/'来源.json').read_text())
    assert info['device']=='P30W-C0-HW0D3' and not info['independent'] and not info['device_control']
    module=here.parents[2]/'Tools/p30w_motion/s2r_interleave'
    for n,h in info['src'].items():assert sha((here if n=='plan.md' else module)/n)==h,n
    assert len(rows('原高差'))==3
    windows=rows('窗口')
    folds=rows('跨场')
    locks=rows('标定')
    anchors=rows('锚点')
    assert (len(windows),len(folds),len(locks),len(anchors))==(354,36,6,204)
    assert len(set(r['source_sha'] for r in windows))==118
    for lock in locks:
        t=lock['train']
        s=lock['side']
        selected=[x for x in windows if x['site']==t and x['side']==s]
        donor=sorted(set(x['pose'] for x in selected))
        held=[x for x in folds if x['train']==t and x['side']==s]
        assert not (set(donor)&{x['pose'] for x in held})
        assert len(donor)==int(lock['count']) and len(donor)+len(held)==12
        assert all(x['session']!=t for x in held)
        def by(k):return np.array([np.mean([float(x[k]) for x in selected if x['pose']==q]) for q in donor])
        for k,field in [('radius','radius_mm'),('calf','calf_mrad')]:
            v=by(k)
            eq(lock[field],np.linalg.lstsq(v[:,None],by('diag_mm'),rcond=None)[0][0])
        assert all(float(lock[k+'_k'])==0. and float(lock[k+'_free'])<0 for k in ('effort0','effort1','PD0','PD1'))
    for r in anchors:assert r['test']!=r['train'] and r['anchor']!=r['predicted']
    trials=rows('试验')
    stats=rows('分窗')
    detail=rows('逐轴')
    bins=rows('百毫秒')
    assert (len(trials),len(stats),len(detail),len(bins))==(30,120,1920,1200)
    assert len({keys(r) for r in trials})==len({r['state_sha'] for r in trials})==30
    for r in trials:
        assert r['train']!=r['clip'][0] and int(r['steps'])==8000
        if r['reseat']=='1':eq(r['minimum_initial_mm'],r['minimum_new_mm'])
        else:eq(r['vertical_mm'],0.)
        if r['mode']=='measured':
            assert r['control_sha']==next(c['applied_sha'] for c in info['clips'] if c['clip']==r['clip'])
    for s in stats:
        k=keys(s)
        axes(s,[v for v in detail if keys(v)==k and v['ms']==s['ms']])
        b=[v for v in bins if keys(v)==k and int(v['end_ms'])<=int(s['ms'])]
        assert len(b)==int(s['ms'])//100
        eq(max(float(v['peak']) for v in b),s['peak'])
        for name,n,count in [('leg','joints','joint'),('rear','joints','joint'),('tilt_deg','imu','n'),('gyro','imu','n')]:
            size=sum(int(v[n]) for v in b)
            assert size==int(s[count])
            eq(s[name],math.sqrt(sum(int(v[n])*float(v[name])**2 for v in b)/size))
        base=next(v for v in stats if keys(v)[:2]==k[:2] and v['ms']==s['ms'] and v['change']=='base')
        good=all(float(s[j])<float(base[j]) for j in ('rear','wheel','leg','tilt_deg','yaw_deg')) and float(s['peak'])<=15
        assert good==(s['better']=='True')
    full,ax=rows('连续'),rows('连续逐轴')
    assert len(full)==15 and len(ax)==240 and len({r['state_sha'] for r in full})==3
    for q in full:
        eq(float(q['sim_deg'])-float(q['real_deg']),q['end_deg'])
        rs=[r for r in ax if r['clip']==q['clip'] and r['change']==q['change']]
        axes(q,rs)
        assert sum(float(r['difference'])>0 for r in rs)==int(q['axes_worse'])
        if q['clip']=='D12':assert int(q['t1'])-int(q['t0'])==52220000000
    print('MATCH 118 windows, 12 poses, 204 anchor pairs, 30 short, 3 continuous, 2160 axis metrics')
if __name__=='__main__':check()
