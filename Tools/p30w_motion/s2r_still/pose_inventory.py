"""Audit reach of the frozen rule on unmodified historic signals. No plant counterfactuals."""
import csv
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from s2r_lighting.approach_source import NEW, sha
from . import pose

ROOT = NEW/'改线'
PINS = {'空场':'cf5a5631b26d2068aba9ed2b1d077142bbf49830b588632c8b11431c178d26d7',
        '单穿':'78a75965188130ae4986c1f47700c5653997fa305f187271795783439bc7383a',
        '后向':'dde2dba805c0b558cb196f9b602ef1b35bcefa649136197ac97dfdc952fe77fe'}


DESIGN = {'空场':'d448fdc811d3c457bd3538ee6be8c2323a8a6ed11ce466797ebb789314108602',
          '单穿':'bfbafaf86924a91172891c31c68bed373576173d915e39fe570b11cf9365be05',
          '后向':'f9e19ef952abfebe3d0b337c174f4eb370ff414c08785b8d36ea2158e0821a32'}


def jobs():
    for group, digest in PINS.items():
        p = ROOT/'核验'/(group+'.csv')
        if sha(p) != digest or sha(ROOT/group/'设计.json') != DESIGN[group]:
            raise ValueError('inventory')
        with p.open(encoding='utf-8-sig') as f:
            rows = list(csv.DictReader(f))
        if len(rows) != 32 or len({r['site'] for r in rows}) != 32:
            raise ValueError('missing sites')
        for row in rows:
            yield group, row


def inspect(job):
    group, info = job
    site = info['site']
    trace = ROOT/info['source']
    unfiltered = next(p for p in trace.parents if p.name == 'lookout')/(site+'-raw.npz')
    monitor = trace.parent.parent/'monitor.npz'
    if sha(trace.with_name('review.json')) != info['log'] or sha(trace) != info['trace'] or sha(unfiltered) != info['raw'] or sha(monitor) != info['monitor']:
        raise ValueError('source digest')
    with np.load(trace) as z, np.load(unfiltered) as f, np.load(monitor) as m:
        obs = z['observations']
        cmd = z['command']
        legs = z['mit'][:, :12, 0]
        raw = f['leg'][160:]
        gz = f['gz'][160:]
        cap = m['anchors'][80:, 1].astype(bool)
    zero = abs(cmd).max(axis=1) <= 1.e-10
    pred, selected = pose.reconstruct(raw, gz, zero, cap, cmd, obs)
    if len(selected) != int(info['split6'])+int(info['split12']):
        raise ValueError('duration')
    diff = np.abs(pred-legs)
    if np.any(diff[:, 4:] > 1.e-12) or np.any(diff[~zero] > 1.e-12):
        raise ValueError('scope')
    edits = diff.max(axis=1)>1.e-12
    starts = np.flatnonzero(np.diff(np.r_[False, zero, False])).reshape(-1, 2)
    events = []
    for i, j in starts:
        where = np.flatnonzero(edits[i:j])+i
        if not len(where):
            continue
        events.append(dict(group=group, site=site, step=int(obs[i, 1])+1, zero_ms=int(i)*20, end_ms=int(j)*20,
                           first_ms=int(where[0])*20, last_ms=int(where[-1])*20, ticks=len(where),
                           max_rad=diff[i:j].max(), blocked=int(obs[where, 7].sum()), trip=int(obs[where, 18].sum()),
                           rate=cmd[i-1, 0], gz=gz[i], gyro400_rad=.02*gz[i:min(j, i+20)].sum(),
                           zero_blocked=int(obs[i, 7]), old_split=selected[int(i)], trace=info['trace']))
    return dict(group=group, site=site, old_end=info['reason'], frames=len(obs), stops=len(starts),
                old_split=len(selected), triggers=len(events), ticks=int(edits.sum()),
                blocked=int(obs[edits, 7].sum()), trip=int(obs[edits, 18].sum()),
                first_ms=events[0]['first_ms'] if events else None, trace=info['trace']), events


def collect():
    with ProcessPoolExecutor(max_workers=5) as pool:
        result = list(pool.map(inspect, jobs()))
    return [r for r, _ in result], [t for _, cases in result for t in cases]
