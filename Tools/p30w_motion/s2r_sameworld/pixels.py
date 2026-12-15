"""Offline audit of dual exposures across a job handoff in the same simulated world."""
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
import json
import numpy as np
from s2r_camloop import audit
from s2r_split.rear import reference2
from s2r_continuum.core import HERE as PRIOR, read, require, sha
from s2r_continuum.auditclock import independent

ROOT = PRIOR.parents[1] / 'task_p30w_s2r_sameworld'
SRC = ROOT / 'main/连续'
DEST = ROOT / 'pixels'
MS = 1_000_000
TAPE = 'a487f34852046884c7832a8d47ed8189b3cadccdc0bd28db6881e9acbfeb4696'
TIMING = 'ee34fcc98dd15b096dcac8755d0ea2036eb11803f43ea2ff5cd6e83a45c1b299'
ARMS = ('before', 'after', 'copy', 'contact')
JOBS = [(a, 'V702') for a in ARMS] + [('normal', f'V{i}') for i in range(701,733)]


@lru_cache(1)
def reference():
    log, pairs = PRIOR/'长测/整场.csv', PRIOR/'延长/逐对.csv'
    require(sha(log) == TIMING and sha(pairs) == TAPE, 'timing input')
    table = np.asarray(independent(read(log)[8:]), dtype='i8')
    names = ('seq', 'front_ns', 'rear_ns', 'dq_ns', 'commit_ns', 'margin_ns')
    raw = [[int(row[k]) for k in names] for row in read(pairs)]
    require(np.array_equal(table, raw) and table.shape == (13456, 6), 'clock derivation')
    return table


def schedule(data, arm):
    require(arm in (*ARMS, 'normal'), 'unknown arm')
    table = data.copy()
    if arm in ('before', 'after'):
        threshold = 411600 if arm == 'before' else 412800
        table[table[:,1] >= threshold * MS, 4] += 480 * MS
    return table


def check_clock(table, pairs, end):
    count = np.searchsorted(table[:,2], end * MS, side='right')
    require(count > 0 and np.array_equal(table[:count], pairs), 'camera table')
    # The archival tail starts at the last available capture tick, not the last delivery.
    final_tick = 20 * ((int(table[-1,2]) + 20 * MS - 1) // (20 * MS))
    return max(0, end - final_tick)


def verify_boundary(cut, b, plant):
    if cut is None:
        require(b.size == 0, 'unexpected second job')
        return 0
    require(type(cut) is int and 0 < cut < 20*len(plant) and cut % 20 == 0, 'handoff tick')
    times = np.arange(cut, min(cut+4000, (len(plant)-1)*20)+1, 20)
    require(b.shape == (len(times),47) and np.array_equal(b[:,0], times)
            and np.all(np.abs(b[:,1] - times/1000 - 3.2) < 1e-6)
            and np.array_equal(b[:,2:], plant[times//20-1]), 'physical discontinuity')
    return len(times)


def window_check(cut, release, serial, window, obs):
    if cut is None:
        require(not window and release is None and serial is None, 'unearned handoff')
        return None
    require(serial == obs[cut//20,15], 'home serial')
    for i, row in enumerate(window, 1):
        t = cut + i * 20
        require(row['t'] == t and t//20 < len(obs) and row['serial'] == obs[t//20,15]
                and row['age_ms'] == obs[t//20,16] and bool(row['ready']) == (t == release),
                'noncontinuous observation')
    if release is None:
        return None
    require(window and window[-1]['t'] == release and release - cut >= 3000
            and window[-1]['serial'] > serial and release - window[-1]['age_ms'] >= cut,
            'stale opening frame')
    return int(window[-1]['serial'])


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def audit_handoff(path, rounds, pairs, end):
    cut, release = rounds['cut'], rounds['release']
    seam = path.with_name('boundary.npz')
    home = path.with_name('home.json')
    require(home.exists() == (cut is not None), 'first closure')
    with np.load(path) as z, np.load(seam) as boundary:
        n = end // 20
        sizes = dict(warm=(160,13), plant=(n,45), command=(n,3), requested=(n,3),
                     mit=(n,16,6), observations=(n,20))
        a = {key:z[key] for key in sizes}
        require(all(a[k].shape == size and np.isfinite(a[k]).all() for k,size in sizes.items()),
                'trajectory shape')
        obs = a['observations']
        require(np.array_equal(obs[:,0], np.arange(n)*20), 'control ticks')
        require(np.array_equal(z['pairs'][:12,:2], np.c_[np.arange(12)//2, np.arange(12)%2]),
                'warm serials')
        count = verify_boundary(cut, boundary['records'], a['plant'])
    serial = None
    if cut is not None:
        event = load(home)
        require(event['home'] == cut and event['session'] != rounds['session'], 'home event')
        serial = event['serial']
    window = rounds['window']
    fresh = window_check(cut, release, serial, window, obs)
    detail = dict(cut_ms=cut, release_ms=release, boundary_count=count, checked_states=count*45,
                  window_ticks=len(window), home_serial=serial, release_serial=fresh,
                  home_inflight=None, first_new_serial=None, first_new_front_ns=None,
                  release_front_ns=None, release_rear_ns=None, release_age_ms=None,
                  second_ticks=0, second_pairs=0, boundary_sha=sha(seam))
    if cut is not None:
        j = int(np.searchsorted(pairs[:,1], cut*MS))
        detail.update(home_inflight=int(((pairs[:,2] <= cut*MS) & (pairs[:,4] > cut*MS)).sum()),
                      second_ticks=(end-cut)//20, second_pairs=len(pairs)-j)
        if j < len(pairs):
            detail.update(first_new_serial=int(pairs[j,0]-1), first_new_front_ns=int(pairs[j,1]))
    if fresh is not None:
        x = pairs[fresh-6]
        require(x[0] == fresh+1 and x[1] >= cut*MS and x[4] <= release*MS, 'stale delivery')
        detail.update(release_front_ns=int(x[1]), release_rear_ns=int(x[2]),
                      release_age_ms=window[-1]['age_ms'])
    return detail


def inspect_case(arm, site):
    require((arm,site) in JOBS, 'unregistered case')
    root = SRC / arm / site
    require((SRC/'日志'/f'{arm}_{site}.log.rc').read_text().strip() == '0', 'unfinished')
    p, = root.rglob('trace.npz')
    raw, = root.rglob('camera.npz')
    review, log = p.with_name('review.json'), p.with_name('rounds.json')
    settings = raw.with_name('设计.json')
    meta, rounds, design = map(load, (review, log, settings))
    case = load(p.parent.parent/'case.json')
    reg = design['unified']
    require(reg.get('anchor') == sha(Path(__file__).with_name('anchor.py')) and not design['device']
            and reg['sameworld']['clock'] == TAPE and reg['sameworld']['arm'] == rounds['arm'] == arm
            and rounds['offline'] and not rounds['hardware'] and meta['layout'] == case['site'] == site
            and meta['model'] == 'sr9' and rounds['fault'] == meta['fault']
            and case['decision'] == sha(review) and case['npz'] == sha(p), 'identity')
    end = rounds['counter']
    require(end == case['ms'] and end % 20 == 0, 'end')
    with np.load(raw) as z:
        pairs = z['pairs']
    table = schedule(reference(), arm)
    tail = check_clock(table, pairs, end)
    seam = audit_handoff(p, rounds, pairs, end)
    # Independent B/D timing; supersample directly at 192x108 and reduce with NumPy.
    # The generator integrates its four rays inside the 96x54 C++ render loop.
    with patch.object(audit,'sequence',lambda _:table), patch.object(audit.Room,'frame',reference2):
        camera, _ = audit.camera(raw.parents[1], p, arm, meta, design)
    require(camera['pairs'] == len(pairs) and camera['pixels'] == 2*len(pairs)
            and camera['delivered']+camera['pending'] == len(pairs), 'frame counts')
    if tail:
        require(camera['fault_ms'] is not None and camera['fault_ms'] >= pairs[-1,2]/MS,
                'unmarked clock exhaustion')
    row = dict(end_ms=end, reason=rounds['reason'], trajectory_ticks=end//20, update_ticks=end//20+1,
               last_front_ns=int(pairs[-1,1]), last_rear_ns=int(pairs[-1,2]),
               last_commit_ns=int(pairs[-1,4]), tail_no_exposure_ms=tail,
               tape_exhausted=int(tail>0), raw_classified=2*len(pairs), checked_lenses=2,
               source=p.relative_to(ROOT).as_posix(), trace_sha=case['npz'], review_sha=case['decision'],
               rounds_sha=sha(log), design_sha=sha(settings), **camera)
    return dict(arm=arm, site=site, **row), dict(arm=arm, site=site, **seam)


if __name__ == '__main__':
    from s2r_sameworld.pixels_batch import main
    main()
