"""Sparse 1 Hz natural-render pressure test and exhaustive non-zero archive checks."""
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import numpy as np
from s2r_scenecam.edge_run import MAIN, jobs, sha
from s2r_scenecam.edge_eval import diagnose
from .guard_eval import flag

PRIOR = '351e36ad4b4f572421f9fcf2b038ee41f7311d8f5f0102ad4395d01494228fee'


def streak(times, step):
    runs = longest = count = 0
    last = None
    for t in times:
        if last is None or t-last != step:
            runs += 1
            count = 0
        count += 1
        longest = max(count, longest)
        last = t
    return runs, longest


def recount(rgb, raw, old):
    z = diagnose(rgb)
    if (z['raw'], z['vote']) != (raw, old):
        raise ValueError('old archive code')
    new = flag(rgb, old)
    if old and new != old:
        raise ValueError('released nonzero')
    return new


def verify(task):
    group, item = task
    batch, site, profile = item['episode'][:3]
    p = MAIN/group/batch/'medium'/profile/'lookout/mask/alert'/(site+'-rgb.npz')
    expected = item['rec']['record']['record']['exposure']
    if sha(p) != expected:
        raise ValueError('RGB archive changed')
    with np.load(p) as npz:
        clock = npz['clock']
        rgb = npz['rgb']
    i = np.arange(len(clock))
    if (rgb.shape != (len(i), 54, 96, 3) or not np.array_equal(clock[:, :2],
            np.column_stack((i//2*100, i % 2)))):
        raise ValueError('archive shape')
    records = []
    checked = []
    for cam in [0, 1]:
        view = clock[:, 1] == cam
        sampled = view & (clock[:, 0] % 1000 == 0) & (group == '空场')
        indices = np.flatnonzero(sampled | (view & (clock[:, 3] != 0)))
        extra = []
        for j in indices:
            t, _, raw, old = map(int, clock[j])
            new = recount(rgb[j], raw, old)
            if old == 2:
                checked.append((group, site, cam, t, sha256(rgb[j].tobytes()).hexdigest()))
            if new != old:
                extra.append(t)
        n_runs, longest = streak(extra, 1000)
        sampled_codes = clock[sampled, 3]
        records.append(dict(group=group, site=site, cam=cam, rgb_sha256=expected,
                            grid=int(view.sum()), sampled=int(sampled.sum()),
                            old0=int((sampled_codes == 0).sum()), old1=int((sampled_codes == 1).sum()),
                            old2=int((sampled_codes == 2).sum()), extra=len(extra), runs=n_runs,
                            longest_samples=longest, extra_slots_ms=' '.join(map(str, extra)),
                            checked=int(len(indices)), preserved1=int((clock[indices, 3] == 1).sum()),
                            preserved2=int((clock[indices, 3] == 2).sum())))
    return records, checked


def collect():
    p = MAIN.parent/'edge/正式/无效帧.csv'
    if sha(p) != PRIOR:
        raise ValueError('prior invalid catalog')
    with p.open(encoding='utf-8-sig') as f:
        expected = [(r['group'], r['site'], int(r['cam']), int(r['slot_ms']), r['pixels'])
                    for r in csv.DictReader(f)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(verify, jobs()))
    checked = [z for _, ties in results for z in ties]
    if len(checked) != 92 or sorted(checked) != sorted(expected):
        raise ValueError('invalid frame equality')
    return [r for records, _ in results for r in records]


if __name__ == '__main__':
    rows = collect()
    for group in ['空场', '单穿', '后向']:
        seq = [z for z in rows if z['group'] == group]
        print(group, {key: sum(z[key] for z in seq) for key in
                      'sampled old0 old1 old2 extra runs checked preserved1 preserved2'.split()},
              max(z['longest_samples'] for z in seq))
