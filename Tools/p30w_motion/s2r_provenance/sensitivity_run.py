"""Counterfactual first veto on unchanged traces, with archive and packet checks."""
from pathlib import Path
import csv
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
from . import fixture, stereo
from .sensitivity import metric, first, classify, local


ARCHIVE = '118d97213190b30b8007eca49f735c7ca296289b53de3255730719fff42b3be4'
SIGMAS = (.10,.05,.20,.40)
QUANT = {3:1., 4:.1, 2:10.}
BIASES = (0,2,3)
LIMITS = (2.5,1.25)


def check(ok, text):
    if not ok:
        raise ValueError(text)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_text())


def read(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def save(p, rows):
    with p.open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def inputs(old, new):
    check(sha(old/'SHA256SUMS') == ARCHIVE, "prior manifest")
    manifest = {line[68:]:line[:64] for line in (old/'SHA256SUMS').read_text().splitlines()}

    def approved(p):
        check(sha(p) == manifest[str(p.relative_to(old))], str(p))
        return p

    def case(folder, row, trial, witness=None):
        root = folder/'45'/trial
        meta = load(approved(root/trial/'bounded/地图.json'))[row['site']]
        p = root/row['folder']
        receipt = load(approved(p/'result.json'))
        trace = approved(p/receipt['name']/'trace.npz')
        check(receipt['map_sha'] == meta['hash'] and receipt['npz'] == row['trace'] == sha(trace), "binding")
        if witness:
            check(witness['entry']['row']['trace'] == row['trace'], 'witness trace')
            loc = new/('冻结/legacy' if trial=='common' else '典型/clean')
            path = loc/'45'/trial/row['folder']/'witness.npz'
            check(sha(path) == witness['proof'], 'witness proof')
        else:
            path = None
        return row, trace, np.asarray(meta['size'])/2, path, witness

    sample = {v['site']:v for v in load(new/'典型/运行.json')}
    check(len(sample) == 14, 'sample')
    jobs = []
    for prefix, base in [('视场复核','视场'), ('新图复核','新图/lens')]:
        for row in read(approved(old/prefix/'任务.csv')):
            if row.get('method','lens') != 'lens':
                continue
            row.update(folder=row['source'], onset=None, release=None)
            jobs.append(case(old/base, row, 'normal', sample.get(row['site'])))
    check(len(jobs) == len({j[0]['site'] for j in jobs}) == 80, 'sites')
    for item in load(approved(old/'同长对照/运行.json')):
        if item['mu'] == 240:
            row = item['record']['row']
            path = new/'冻结/legacy'/f"{row['site']}_{row['model']}.json"
            jobs.append(case(old/'同长对照/240', row, 'common', load(path)))
    check(len(jobs) == 84 and sum(j[-1] is not None for j in jobs) == 18, 'coverage')
    return jobs


def compare(path, witness, center, ticks, xy, arrival, uv, err, avg, i, why):
    """All packet fields and all Gate fields, including the latched tail."""
    sample = ticks[arrival-3]
    local_packets = np.column_stack([ticks,np.arange(len(ticks)),ticks,ticks,ticks,
                                    np.zeros(len(ticks)),np.ones(len(ticks)),xy])
    ref = np.column_stack([ticks[arrival],np.arange(len(arrival)),sample,sample+40,
                           sample+60,np.full(len(arrival),4),np.ones(len(arrival))])
    seen = np.zeros(len(ticks))
    seen[arrival] = 1
    seen = seen.cumsum()
    residual = np.full(len(ticks), -1.)
    residual[arrival] = err
    mean = np.r_[-1.,avg][seen.astype(int)]
    latched = np.zeros(len(ticks))
    alarm = None
    if i is not None:
        j = arrival[i]
        alarm = int(ticks[j])
        latched[j:] = 1
        seen[j:], residual[j:], mean[j:] = seen[j], residual[j], mean[j]
    checks = np.column_stack([ticks,seen,latched,residual,mean])
    check(witness['reason'] == why and witness['alarm'] == alarm, 'verdict')
    with np.load(path) as z:
        for key, expected in [('center',center),('reference',ref),('corners',uv),('local',local_packets)]:
            np.testing.assert_array_equal(z[key],expected,err_msg=str(path))
        np.testing.assert_array_equal(z['checks'][:,:3],checks[:,:3])
        np.testing.assert_allclose(z['checks'][:,3:],checks[:,3:],rtol=0,atol=1e-12)
        delta = abs(z['checks']-checks).max()
    return dict(ticks=len(ticks), pairs=len(arrival), alarm=alarm, reason=why, max_diff_m=delta,
                proof=witness['proof'])


def run(job):
    row, trace, center, witness_path, witness = job
    with np.load(trace) as z:
        q = np.vstack([z['warm'][:,:7], z['plant'][:,:7]])
    ticks = fixture.START + 20*np.arange(len(q))
    arrival = np.arange(3, len(q), 2)
    uv0 = stereo.project(center, q[arrival-3])
    onset, resume = row['onset'], row['release']
    index = None if onset is None else int(np.flatnonzero(ticks==onset)[0])
    earliest = None if index is None else int(ticks[arrival[arrival-3 > index][0]])
    positions = {d:local(q,d,index) for d in QUANT}
    default = 2000+int(row['site'][1:])
    summary = dict(site=row['site'],model=row['model'],trace=row['trace'],onset=onset,
                   first_changed_delivery=earliest, release=resume, ticks=len(q), pairs=len(arrival))
    proof = None
    rows = []
    for rep in range(1 if onset is None else 32):
        seed = default+1000*rep
        for sigma in SIGMAS:
            uv = fixture.noisy(uv0, np.random.default_rng(seed), sigma)
            pos, ok, _ = stereo.reconstruct(center, uv)
            for digits, bias in product(QUANT, BIASES):
                xy = positions[digits]
                err, avg = metric(pos[:,:2]-xy[arrival-3]-[bias/1000.,0.])
                for limit in LIMITS:
                    i, why = first(ok,err,avg,limit/1000.)
                    alarm = None if i is None else int(ticks[arrival[i]])
                    if (sigma,digits,bias,rep,limit) == (.1,3,0,0,2.5) and witness:
                        check(seed == witness['seed'], 'noise')
                        proof = compare(witness_path,witness,center,ticks,xy,arrival,uv,err,avg,i,why)
                    verdict = ('pass' if i is None else 'veto') if onset is None else classify(alarm,onset,earliest,resume)
                    rows.append(dict(site=row['site'],model=row['model'],seed=seed,px=sigma,
                                     quantum_mm=QUANT[digits],bias_x_mm=bias,threshold_mm=limit,
                                     alarm_ms=alarm,reason=why,outcome=verdict,
                                     lead_ms=resume-alarm if onset and verdict=='caught' else None))
    return summary, rows, proof


def main(old,new,out):
    jobs = inputs(old,new)
    with ProcessPoolExecutor(max_workers=7) as pool:
        results = list(pool.map(run,jobs))
    out.mkdir()
    save(out/'轨迹.csv',[s for s,_,_ in results])
    save(out/'逐时核验.csv',[dict(site=s['site'],model=s['model'],**p) for s,_,p in results if p])
    save(out/'正常.csv',[r for s,rows,_ in results if s['onset'] is None for r in rows])
    save(out/'故障.csv',[r for s,rows,_ in results if s['onset'] is not None for r in rows])


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
