"""Counterfactual diagnostic only. Changing delivery rate does not change the saved trials."""
from pathlib import Path
import tempfile,sys
import numpy as np
from s2r_unified.long_check import lagged
from s2r_unified.audit import sha,save
from s2r_gapstudy.review import read
from s2r_rate.clock import HERE

def run(directory):
    out=[]
    for table,root in [('三十','正式'),('十五','半速')]:
        for row in read(HERE/table/'执行.csv'):
            if row['reason']!='camera_stuck':continue
            site=row['site']
            path=HERE/root/'试验/pauseC/4/ok'/site
            with np.load(path/'单穿/unified.npz') as data:g=data['received']
            with np.load(path/'单穿/camera.npz') as data:times=data['pairs']
            src,=path.rglob('*-rgb.npz')
            assert sha(src)==row['rgb_sha']
            idx=np.flatnonzero(g[:,11])[0]
            assert int(g[idx,0])==int(row['fault_ms']) and g[idx,10]==1 and g[idx,7]==0 and g[idx,11] in (1,2)
            side=int(g[idx,11])-1
            with np.load(src) as data:pixels=data['rgb'].reshape(-1,2,54*96*3)[:idx+1]
            assert np.array_equal(lagged(pixels),g[:idx+1,8:10])
            assert np.all(pixels[-6:,side]==pixels[-1,side]) and np.any(pixels[-7,side]!=pixels[-1,side])
            span=times[idx,side+1]-times[idx-5,side+1]
            for step in range(1,4):
                for phase in range(step):
                    serial=np.arange(phase,idx+1,step)
                    crop=pixels[phase::step]
                    signal=lagged(crop)
                    armed=g[phase:idx+1:step,10]>0
                    hit=np.flatnonzero(signal.any(axis=1)&armed)
                    i=int(serial[hit[0]]) if len(hit) else None
                    if step==1:assert i==idx
                    out.append(dict(site=site,source_hz=row['hz'],side=side,trigger=int(row['fault_ms']),
                          six_ns=span,stride=step,phase=phase,n=len(serial),repeat=int(bool(len(hit))),
                          first_ms=int(g[i,0]) if i is not None else None,first_lag=int(max(signal[hit[0]])) if len(hit) else None))
    assert len(out)==168
    save(directory,'报警前缀',out)
    for hz in ['30','15']:
        for step in (1,2,3):
            values=[x for x in out if x['source_hz']==hz and x['stride']==step]
            print(hz,step,len(values),sum(x['repeat'] for x in values),min(x['six_ns'] for x in values),max(x['six_ns'] for x in values))
if __name__=='__main__':
    if sys.argv[1]=='build':run(HERE)
    elif sys.argv[1]=='verify':
        with tempfile.TemporaryDirectory() as f:
            p=Path(f)
            run(p)
            assert sha(p/'报警前缀.csv')==sha(HERE/'报警前缀.csv')
    else:raise ValueError('mode')
