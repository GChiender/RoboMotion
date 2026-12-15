"""Independent evidence audit. Read-only."""
import sys,csv,json,re,hashlib
from pathlib import Path
import numpy as np
root=Path(sys.argv[1])
copy=Path(sys.argv[2])
info=json.loads((root/'results.json').read_text())
for f in copy.iterdir():assert (root/f.name).read_bytes()==f.read_bytes()
for p in re.findall(r'\]\(([^)]+)\)',(root/'轮地支撑复核.md').read_text()):
    assert (root/p).is_file()
with (root/'仿真评分.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
assert len(rows)==360
for label in ['first','second']:
    signals=dict(np.load(root/(label+'.npz'),allow_pickle=False))
    t=signals['board_ns']
    assert np.all(np.diff(t)==2000000) and len(t)==info[label]['samples']
    assert np.min(signals['sim_force'])>=0
    for field in ('state','imu','mit'):
        assert np.min(signals['real_'+field+'_age_ns'])>=0
    for r in rows:
        if label!=r['组']:continue
        l=r['轮']
        legs=np.array(list(signals['legs']))
        i=slice(None) if l=='all' else int(np.nonzero(legs==l)[0][0])
        if r['方向']=='whole':mask=t!=t[0]
        else:
            a,b=signals['edges'][int(r['方向']=='CW')]
            mask=(t>=a+10**9)&(t<b-10**9)
        v=signals['sim_flag_'+r['方法']][mask,i]
        ix=v>=0
        estimate=v[ix]>0
        truth=signals['sim_force'][mask,i][ix]>=float(r['支持阈值N'])
        ba=(estimate[truth].mean()+1-estimate[~truth].mean())/2.
        assert abs(ba-float(r['ba']))<1e-9
        assert abs(ix.mean()-float(r['coverage']))<1e-9
    print(label,'rescore passed',len(t),'samples')
static=json.loads((root/'static.json').read_text())
frozen=json.loads((root/'static_frozen.json').read_text())
assert frozen['first_end']<static['first']['edge']<static['second']['windows'][0]['start']
rot=np.array(frozen['R'])
np.testing.assert_allclose(rot@rot.T,np.eye(3),atol=1e-10)
for group in ('first','second'):
    for w in static[group]['windows']:
        for method,n in [('raw',w['u']),('fit',rot@w['u']),('acc',w['acc'])]:
            heights=np.array(w['centres'])@n
            cosine=np.array(w['axes'])@n
            z=heights-.108*np.sqrt(1-cosine**2)-.0225*abs(cosine)
            assert abs(1000*np.ptp(z)-w[method+'_span_mm'])<1e-8
print('static and links checked')
