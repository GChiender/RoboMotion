"""Repeat the two nominal-resolution noise settings without rerunning dynamics."""
from pathlib import Path
import sys

import numpy as np

from .sensitivity_run import (inputs, read, save, fixture, stereo, local, first,
                              metric, check, LIMITS, ProcessPoolExecutor)


def repeated(job):
    row, trace, center, *_ = job
    with np.load(trace) as z:
        q = np.vstack([z['warm'][:,:7], z['plant'][:,:7]])
    xy = local(q, 3, None)[:-3:2]
    uv0 = stereo.project(center, q[:-3:2])
    start = 2000+int(row['site'][1:])
    output = []
    for sigma in [.10, .20]:
        masks = {limit:0 for limit in LIMITS}
        invalid = 0
        peaks = []
        for rep in range(32):
            seed = start+1000*rep
            uv = fixture.noisy(uv0, np.random.default_rng(seed), sigma)
            pos, ok, _ = stereo.reconstruct(center, uv)
            err, avg = metric(pos[:,:2]-xy)
            invalid += int(not ok.all())
            peaks.append(avg.max()*1e3 if ok.all() else np.nan)
            for limit in LIMITS:
                i, why = first(ok,err,avg,limit/1000)
                if i is not None:
                    masks[limit] |= 1<<rep
        for limit, mask in masks.items():
            output.append(dict(site=row['site'], px=sigma, threshold_mm=limit,seed0=start,
                               n=32, stopped=mask.bit_count(), bitmask=hex(mask), bad_geometry=invalid,
                               peak_valid_mm=float(np.nanmax(peaks))))
    return output


def main(old, new, out):
    previous = {(r['site'],float(r['px']),float(r['threshold_mm'])):r['outcome']
                for r in read(out/'正常.csv') if float(r['quantum_mm']) == 1 and r['bias_x_mm']=='0'}
    jobs = [j for j in inputs(old,new) if j[0]['onset'] is None]
    with ProcessPoolExecutor(max_workers=7) as pool:
        results = [r for task in pool.map(repeated,jobs,chunksize=1) for r in task]
    for row in results:
        key = row['site'], row['px'], row['threshold_mm']
        check(bool(int(row['bitmask'],16)&1) == (previous[key]=='veto'), 'baseline alignment')
    save(out/'重复正常.csv', results)


if __name__ == '__main__':
    main(*map(Path,sys.argv[1:]))
