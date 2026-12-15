"""Archival labels, paired direction scores, clock and onset provenance."""
from pathlib import Path
import sys
import numpy as np
from . import initial_run as r
from .initial_run import NAMES,FORECAST,c
from s2r_provenance.drive_score import sensitivity

SOURCE = 'f663cdd0fc6f27fcbf231abfa0b6943802e47764692d1707aa8141b487653e2d'


def onset(inputs, old, out):
    file = old.parent/'边沿时标01/起转128.csv'
    c.require(c.sha(file)==SOURCE,'onset digest')
    rows = []
    for rec in c.read(file):
        turn = rec['turn']
        source = turn[:2] if turn.startswith('D') else turn
        phase = '开发' if source in c.TRAIN else '复验'
        raw,_ = c.s.state.source(inputs,source)
        t = int(rec['mit_ns'])
        c.require(t in raw['target_board_ns'],'MIT')
        if int(rec['observable']):
            clock = raw['state_board_ns']
            k = clock.searchsorted(int(rec['first_ns']))
            c.require(clock[k]==int(rec['first_ns']) and clock[k-1]==int(rec['previous_ns']),'bracket')
            np.testing.assert_allclose((clock[k-1:k+1]-t)/c.MS,
                                       [float(rec['lower_ms']),float(rec['upper_ms'])],atol=1e-10,rtol=0)
            j = list(raw['joint_names']).index(rec['joint'])
            np.testing.assert_allclose(raw['state'][k-1:k+1,j,1],
                                       [float(rec['previous_dq']),float(rec['first_dq'])],atol=1e-6)
        rows.append(dict(phase=phase,**{k:rec[k] for k in ('turn','joint','mit_ns','onset_status',
                       'observable','lower_ms','upper_ms','isolated')}))
    c.require(len(rows)==128 and sum(int(x['observable']) for x in rows)==21,'onset coverage')
    c.csv_out(out/'历史启动时延.csv',rows)


def clock_evidence(raw, start, meta, clocks):
    times = raw['target_board_ns']
    events = np.flatnonzero(np.diff(raw['target'][:,:,:2],axis=0).any(axis=(1,2)))+1
    for at in start:
        k = times[events].searchsorted(at)
        j = events[k-5:k]
        np.testing.assert_array_equal(c.s.state.updates(raw['target'][:times.searchsorted(at)],5),j)
        offset,first = c.s.timing.anchor(times[j],at)
        future = events[k:k+10]
        c.require((np.diff(np.r_[j[-1],future])==10).all(),'clock gap')
        phase = at+(0 if first else 10*c.MS)+c.s.timing.PHASE+np.arange(10)*20*c.MS
        desired = phase+offset
        applied = phase+((offset+c.STEP//2)//c.STEP)*c.STEP
        true = times[future]
        c.require(true[-1] < at+200*c.MS and true[0]>=at,'pairing')
        for n in range(10):
            clocks.append(dict(meta,start_ns=at,index=n,mit_ns=true[n],predicted_ns=desired[n],
                rounded_ns=applied[n],estimated_minus_board_ms=(desired[n]-true[n])/c.MS,
                rounded_minus_board_ms=(applied[n]-true[n])/c.MS))


def run(inputs, old, out):
    r.validate(inputs,old,out)
    par = c.load(old.parent/'坡度辨识01/冻结.json')['estimate']
    axes,paired,clocks,initial = [],[],[],[]
    for stage in ('开发','复验'):
        folder = out/stage
        for segment,row in enumerate(c.read(folder/'轨迹.csv')):
            tag = row['segment']
            z,errors = r.errors(inputs,folder,row,par)
            meta = dict(stage=stage,segment=tag,source=row['source'])
            raw,_ = c.s.state.source(inputs,row['source'])
            clock_evidence(raw,z['start'],meta,clocks)
            with np.load(folder/(tag+'_initial.npz'))as f:
                mean = f['points'][:,1,0]
                sd = (f['points'][:,2,0]-mean)/np.sqrt(3)
                prior = r.prior.load_speed(old/'一致性'/stage/(tag+'_speed.npz'))
                for j,at in enumerate(z['start']):
                    v = dict(meta,at_ns=at,history_m_s=mean[j],scale_m_s=sd[j],
                             instant_m_s=f['points'][j,0,0],agree_m_s=prior[j,0,0])
                    for k,wheel in enumerate(['FL','FR','RL','RR']):
                        v[wheel+'_v_m_s'] = f['values'][j,0,k]
                        v[wheel+'_gap_mm'] = f['gaps'][j,0,k]*1000
                        v[wheel+'_weight'] = f['weights'][j,0,k]
                    initial.append(v)
            labels = [z['axes'][12:],z['axes'][:12],['gx','gy','gz'],['tilt'],['heading']]
            for h in (0,4,9):
                for field,err,names in zip(r.LABELS,errors,labels,strict=True):
                    info = dict(meta,time_ms=20*(h+1),metric=field,count=len(mean))
                    for idx in (2,3,8,9):
                        pair = err[:,[1,idx],h]
                        details = dict(info,model=(NAMES+FORECAST)[idx])
                        paired.append(dict(details,**sensitivity(pair,20261212+segment)))
                        full,candidate = np.mean(pair**2,axis=0)**.5
                        axes.extend([dict(details,axis=name,full=p,candidate=q,delta=q-p)
                                     for name,p,q in zip(names,full,candidate,strict=True)])
    onset(inputs,old,out)
    for path,rows,n in [('初态.csv',initial,330),('逐轴.csv',axes,2016),
                        ('分向配对.csv',paired,480),('发布时钟.csv',clocks,3300)]:
        c.require(len(rows)==n,'coverage '+path)
        c.csv_out(out/path,rows)
    st = c.s.au.transfer.st
    cfg,_ = st._load(st.SOURCE)
    c.require(cfg['urdf_sha256']==c.load(old/'模型依据.json')['URDF'],'URDF drift')
    c.write(out/'模型依据.json',dict(urdf=cfg['urdf_sha256'],sr9=cfg['sr9_fixed_sha256'],
        sr8=cfg['sr8_frozen_sha256'],step_ns=cfg['step_ns'],fit1=c.base.config('fit1',0.),
        onset=SOURCE,code={p.name:c.sha(p) for p in sorted(Path(__file__).parent.glob('initial*.py'))}))


if __name__=='__main__':
    *files,old,out = map(Path,sys.argv[1:])
    run(tuple(files),old,out)
