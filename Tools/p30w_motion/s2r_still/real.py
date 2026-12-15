"""Archived SR9/full on native board clocks. A fitted interpretation never drives the plant."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from s2r_jointpatrol.turn_sim import fingerprint
from s2r_pivot import free
from s2r_prefix import score, turns
from s2r_scenecam.coast_analysis import phases
from s2r_transfer.sessions import URDF, SHA, sha, require
from .real_inventory import table, scan
from .real_math import MS, modes, ratio, partition, blocks

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT/'unit_tests/task_p30w_s2r_still/real'
PRIOR = ROOT/'unit_tests/task_p30w_s2r_scenecam/coast'
PIN = '054fac7f859c0f3c7589b025fff8582a18c466e65b1c1b5f2eae8b726984f0b6'
LABELS = ('FL','FR','RL','RR','common','side','rear','diagonal','gyro_z','side_extra')


def load_rows(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def save(path, o):
    with path.open('x',encoding='utf-8') as f:
        json.dump(o,f,indent=2,ensure_ascii=False,allow_nan=False,default=lambda v:v.item())
        f.write('\n')


def pins():
    manifest = PRIOR/'SHA256SUMS'
    require(sha(manifest)==PIN and sha(URDF)==SHA,'prior or urdf')
    for line in manifest.read_text().splitlines():
        digest, name = line.split('  ',1)
        require(sha(ROOT/name)==digest,name)
    return {'coast':PIN, 'urdf':SHA, 'plan':sha(HERE/'plan.md'),
            **{p.name:sha(p) for p in sorted(Path(__file__).parent.glob('real*.py'))}}


def rms(x):
    return float(np.sqrt(np.mean(x**2)))


def read(split):
    for key,r,a,_ in free.source(split):
        base, = [row for row in load_rows(PRIOR/'正式'/(key[0]+'全程.csv'))
                 if row['sequence']==key and row['arm']=='base']
        z = free.original(key,'full')
        np.testing.assert_array_equal(z['t'],a['t'])
        np.testing.assert_array_equal(z['axes'],a['names'])
        require(tuple(z['axes'][12:])==tuple(n+'_foot_joint' for n in LABELS[:4]),'wheel order')
        for name,field in [('mit','mit'),('sensor','log'),('se2','shaped')]:
            require(base[name+'_sha']==fingerprint(z[field]),'trace '+name)
        obs = score.aligned(r,z)
        t = a['t'][1:]
        require(np.all(np.diff(t)==20*MS) and t[-1]==int(base['end_ns']) and
                a['t'][0]==int(base['start_ns']),'time')
        i = r['raw_imu_send_ns'].searchsorted(t,'right')-1
        j = r['send_ns'].searchsorted(t,'right')-1
        tick = obs['ticks']
        k = tick.searchsorted(t,'right')-1
        age = np.c_[t-tick[k], t-r['raw_target_send_ns'][obs['k'][k]]]/MS
        valid = abs(obs['offset'][k])<=1
        require(k.min()>=0 and valid.any() and age.min()>=0 and age.max()<=10,'MIT age')
        real = np.c_[obs['actual'][1:,12:], r['raw_imu'][i,5]]
        model = np.c_[obs['sim'][1:,12:], z['x'][1:,9]]
        err = model-real
        for name,v in [('right_rear',err[:,3]),('wheel',err[:,:4]),('gyro_z',err[:,4])]:
            np.testing.assert_allclose(rms(v),float(base[name+'_rmse']),atol=1e-12,rtol=0.)
        sim_cmd = z['mit'][k,12:,1]
        order = [list(r['joint_names']).index(name) for name in z['axes'][12:]]
        real_cmd = r['raw_target'][obs['k'][k]][:,order,1]
        np.testing.assert_array_equal(sim_cmd-real_cmd, obs['mit'][k,12:,1])
        if key=='D12':
            windows = {e:m for e,p,m in phases(t,*turns.segments(r,a)) if p=='cruise'}
        else:
            on,off = r['cmd_t'][(r['cmd_t']>=a['t'][0]) & (r['cmd_t']<=t[-1])
                           & np.diff(r['cmd'][:,2]!=0,prepend=False)]
            windows = {key:(t>=on+1000*MS)&(t<off)}
        cruise = sum(windows.values())
        require(cruise.max()==1 and all(m.any() for m in windows.values()),'disjoint')
        clock = dict(sequence=key,t0=a['t'][0],last=t[-1],n=len(t),n_cruise=int(cruise.sum()),
            max_imu_age_ms=max(t-r['raw_imu_send_ns'][i])/MS,max_joint_age_ms=max(t-r['send_ns'][j])/MS,
            max_pair_skew_ms=max(abs(obs['offset'][k])),excluded=int((~valid).sum()),
            min_age_ms=age.min(),max_age_ms=age.max(),rr_rmse=rms(err[:,3]),
            sim_sha=fingerprint(z['x']),mit_sha=base['mit_sha'],se2_sha=base['se2_sha'],
            board_sha=fingerprint(t,real,real_cmd,valid))
        yield dict(key=key,t=t,obs=real,model=model,mit=sim_cmd-real_cmd,
                   valid=valid,windows=windows,clock=clock,cruise=cruise>0)


def estimate(items):
    v = np.concatenate([a['obs'][a['cruise']] for a in items])
    return ratio(v[:,4],modes(v[:,:4])[:,1])


def wide(x,k):
    m = modes(x[:,:4])
    return np.c_[x[:,:4],m,x[:,4],m[:,1]-k*x[:,4]]


def score_window(item,event,use,k,stats,components):
    t = item['t'][use]
    real,model = [wide(item[p][use],k) for p in ('obs','model')]
    valid = item['valid'][use]
    cmd = item['mit'][use]
    cmd = np.c_[cmd,modes(cmd)]
    left = blocks(t,real)
    right = blocks(t,model)
    for tag,source,pred in [('full',real,model),('mean',left[0],right[0]),('within',left[1],right[1])]:
        err = pred-source
        shares = partition(err[:,:4],err[:,8],k)
        meta = dict(sequence=item['key'],window=event,part=tag,n=len(t),n_mit=int(valid.sum()),
                    first=t[0],last=t[-1])
        mse = np.mean(err**2,axis=0)
        np.testing.assert_allclose(mse[:4].mean(),mse[4:8].sum(),atol=1e-12,rtol=1e-11)
        components.append(dict(**meta,rr_mse=mse[3],**shares,wheel_mse=mse[:4].mean(),
                               **{LABELS[j]+'_mse':mse[j] for j in range(4,10)}))
        if tag=='full':
            keep = []
            if valid.any():
                paired = err[valid,:8]
                fixed, wiggle = blocks(t[valid],np.c_[paired,cmd[valid]])
                keep = [np.c_[paired,cmd[valid]],fixed,wiggle]
        for i,name in enumerate(LABELS):
            fields = dict(pair_mse=None,mit_rmse=None,tracking_rmse=None,mit_share=None,tracking_share=None)
            if i<8 and keep:
                values = keep[['full','mean','within'].index(tag)]
                paired, target = values[:,i], values[:,i+8]
                gap = paired-target
                fields.update(pair_mse=np.mean(paired**2),mit_rmse=rms(target),tracking_rmse=rms(gap),
                              mit_share=np.mean(target*paired),tracking_share=np.mean(gap*paired))
                np.testing.assert_allclose(fields['mit_share']+fields['tracking_share'],fields['pair_mse'],atol=1e-12)
            stats.append(dict(**meta,axis=name,observed=source[:,i].mean(),model=pred[:,i].mean(),
                              observed_rms=rms(source[:,i]),model_rms=rms(pred[:,i]),
                              rmse=rms(err[:,i]),**fields))
    for key in ('rr_mse',*shares,'wheel_mse',*(name+'_mse' for name in LABELS[4:])):
        total,slow,fast = [row[key] for row in components[-3:]]
        np.testing.assert_allclose(total,slow+fast,atol=1e-12,rtol=1e-11)


def evaluate(folder):
    meta = pins()
    c = list(read(free.DEV))
    fit = []
    for item in c:
        k = estimate([a for a in c if item is not a])
        v = item['obs'][item['cruise']]
        y = modes(v[:,:4])[:,1]
        fit.append(dict(omit=item['key'],k=k,frames=len(y),baseline=rms(y),rmse=rms(y-k*v[:,4])))
    factor = estimate(c)
    lock = dict(pins=meta,k=factor,source=[a['clock'] for a in c],cross=fit)
    save(folder/'短转.json',lock)
    frozen = json.loads((folder/'短转.json').read_text())
    require(frozen==lock and pins()==meta,'C lock')
    d, = read(free.CHECK)
    k = frozen['k']
    stats, components = [], []
    for a in [*c,d]:
        for name,use in list(a['windows'].items())+[('other',~a['cruise']),('all',np.ones(len(a['t']),bool))]:
            score_window(a,name,use,k,stats,components)
    from .real_extra import run
    extra,summary = run(folder,HERE)
    for label,use in [('C184',extra['cruise']),('other',~extra['cruise']),('all',np.ones(len(extra['t']),bool))]:
        score_window(extra,label,use,k,stats,components)
    save(folder/'补段.json',summary)
    clocks = [a['clock'] for a in [*c,d]]
    require(all(row['last']<summary['start_ns'] or row['t0']>summary['end_ns'] for row in clocks),'overlap')
    table(folder/'时钟.csv',clocks)
    table(folder/'分摊.csv',components)
    table(folder/'对照.csv',stats)
    return d['clock'],k,components


def main(folder):
    clock,k,parts = evaluate(folder)
    scan(folder,clock['t0'],clock['last'])
    finish(folder,clock,k,parts)


def finish(folder,clock,k,parts):
    runs = load_rows(folder/'场次.csv')
    sample = json.loads((folder/'补段.json').read_text())
    top = max(runs,key=lambda r:abs(float(r['outside_peak_deg'])))
    require(top['source']=='C' and sample['start_ns'] < int(top['outside_start_ns']) and
            sample['end_ns'] > int(top['outside_end_ns']), 'exploratory candidate')
    extra = sorted({r['source'] for r in runs if abs(float(r['outside_peak_deg']))>=360})
    save(folder/'摘要.json',dict(k=k,lock=sha(folder/'短转.json'),archived=5,exploratory=1,extra_sha=sha(folder/'补段.json'),
        sessions=len({r['source'] for r in runs}),channels=len(runs),chunks=sum(int(r['chunks']) for r in runs),
        independent_test=False,extra_candidates=extra,baseline='SR9 full',rr=clock['rr_rmse'],
        d=[r for r in parts if r['sequence']=='D12'],tables={p.name:sha(p) for p in sorted(folder.glob('*.csv'))}))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
