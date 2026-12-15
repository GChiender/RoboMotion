"""Recover the exact D12 and C184 50 Hz pairs, plus absolute MIT signals."""
from pathlib import Path
import json
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from s2r_still import real, real_extra
from s2r_still.real import sha, require, free, score, turns, phases, MS, fingerprint, rms
from .phase_math import published

HERE = real.ROOT/'unit_tests/task_p30w_s2r_unseen/phase'
PRIOR = real.HERE/'正式'
PIN = 'e45cfdd0f5de80943d90b82237a82fe077417739ec8873b355c3854fe13f533c'


def census():
    manifest = real.HERE/'SHA256SUMS'
    require(sha(manifest)==PIN, 'prior manifest')
    for line in manifest.read_text().splitlines():
        hashcode,name=line.split('  ',1)
        require(sha(real.ROOT/name)==hashcode,name)
    real.pins()
    return dict(urdf=real.SHA,previous=PIN,plan=sha(HERE/'plan.md'),
                code={p.name:sha(p) for p in sorted(Path(__file__).parent.glob('phase*.py'))})


def from_c():
    old=json.loads((PRIOR/'补段.json').read_text())
    integrate=real_extra.sim.integrate
    capture=[]
    def grab(args,*rest,**kw):
        z=integrate(args,*rest,**kw)
        capture.append(dict(t=args['t'],axes=args['names'],mit=z['mit'],tick=z['tick'],
                            x=z['history'][::40]))
        return z
    with TemporaryDirectory(dir=HERE) as path, patch.object(real_extra.sim,'integrate',grab):
        item,meta=real_extra.run(Path(path),Path(path))
        require(sha(Path(path)/'补段逐轴.csv')==sha(PRIOR/'补段逐轴.csv') and len(capture)==1,
                'C184 reintegration')
        for k in ['state_sha','se2_sha','sensor_sha','raw_sha','mit_sha','start_ns','end_ns','prior']:
            require(meta[k]==old[k],k)
    r=real_extra.archive()
    return 'C184',r,capture[0],{'C184':item['cruise']},rms(item['model'][:,3]-item['obs'][:,3])


def from_d():
    key,r,a,_=next(free.source(free.CHECK))
    z=free.original('D12','full')
    row,=[row for row in real.load_rows(PRIOR/'时钟.csv') if row['sequence']=='D12']
    for k,field in [('sim_sha','x'),('mit_sha','mit'),('se2_sha','shaped')]:
        require(fingerprint(z[field])==row[k],k)
    np.testing.assert_array_equal(z['t'],a['t'])
    windows={e:m for e,p,m in phases(z['t'][1:],*turns.segments(r,a)) if p=='cruise'}
    return key,r,z,windows,float(row['rr_rmse'])


def dataset(key,r,z,windows,baseline):
    obs=score.aligned(r,z)
    t=z['t'][1:]
    names=[f'{side}_{kind}_joint' for kind in ['hip','thigh','calf','foot'] for side in ['FL','FR','RL','RR']]
    require(list(z['axes'])==names and np.all(np.diff(t)==20*MS),'joint order/clock')
    ix=z['tick'].searchsorted(t,'right')-1
    require(ix.min()>=0,'unpublished')
    ti=obs['k'][ix]
    mt=r['raw_target_send_ns'][ti]
    st=z['tick'][ix]
    require(published(t,mt,st).all(),'unpaired MIT')
    require(max(sum(windows.values()))==1 and all(mask.any() for mask in windows.values()),'overlap')
    order=[list(r['joint_names']).index(k) for k in names[12:]]
    target=np.stack([r['raw_target'][ti][:,order,1],z['mit'][ix,12:,1]])
    np.testing.assert_array_equal(target[1]-target[0],obs['mit'][ix,12:,1])
    state=np.stack([obs['actual'][1:],obs['sim'][1:]])
    wheels=state[:,:,12:]
    np.testing.assert_allclose(rms(wheels[1,:,3]-wheels[0,:,3]),baseline,rtol=0,atol=1e-12)
    cmd=r['cmd'][r['cmd_t'].searchsorted(t,'right')-1]
    leg=state[:,:,8:12]
    data=dict(event_windows=windows,t=t,cmd=cmd,leg=leg,feedback=wheels,mit=target,tracking=wheels-target)
    source=dict(key=key,begin_ns=z['t'][0],end_ns=t[-1],n=len(t),cruise=sum(m.sum() for m in windows.values()),
                max_mit_offset_ms=max(abs(mt-st))/MS,max_age_ms=max(max(t-mt),max(t-st))/MS,
                state_sha=fingerprint(z['x']),paired_sha=fingerprint(t,mt,st,state,target,cmd),
                rr_rmse=baseline)
    return data,source
