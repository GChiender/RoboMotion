"""Evaluation-only interventions. Neither source metadata nor synthetic labels enter flag()."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
from s2r_scenecam.edge_eval import diagnose
from . import guard_source as gs, guard_eval as ge
from .real_run import read_one, emit
from .real_eval import alter


TEST = ('woven', 'random', 'gray_noise', 'translucent', 'short', 'half', 'sloped', 'panel')


def change(a, kind, side, seed):
    if kind in gs.DEV:
        return alter(a, kind, side)
    x = a.copy()
    p = x if side == 'l' else x[:, ::-1]
    iy, ix = np.indices((54, 13))
    rng = np.random.default_rng(seed)
    if kind == 'woven':
        shade = rng.integers(46, 220, size=(54, 1, 3))
        p[:, :13] = shade + rng.integers(-3, 4, size=(54, 13, 3))
    elif kind == 'random':
        p[:, :13] = rng.integers(25, 226, size=(54, 13, 3))
    elif kind == 'gray_noise':
        p[:, :13] = rng.integers(25, 226, size=(54, 13, 1))
    elif kind == 'translucent':
        p[:, :13] = np.rint(.5*p[:, :13] + .5*(210-3*iy[:, :, None]))
    elif kind in ('short', 'half'):
        height = 17 if kind == 'short' else 36
        p[9:9+height, :13] = [57, 180, 126]
    elif kind == 'sloped':
        p[:, :13][ix < 5 + iy//7] = [213, 196, 90]
    elif kind == 'panel':
        # A benign flat facade with an abrupt vertical boundary is indistinguishable locally.
        p[:, :13] = [50, 202, 213]
    else:
        raise ValueError('unknown case')
    return x


def analyze(r):
    x = read_one(r)
    z = diagnose(x)
    old = z['vote']
    new = ge.flag(x, old)
    if old and old != new:
        raise ValueError('nonmonotonic')
    arm = r['event'] != 'Dother' or r['seq'] % 10 == 0
    record = dict(event=r['event'], camera=r['camera'], seq=int(r['seq']),
                  segment=r['segment'], idx=r['idx'], board_ns=int(r['board_ns']),
                  jpeg_sha256=r['sha256'], reason=z['reason'], old=old,
                  score=ge.score(x), candidate=new, added=int(new != old), probe=int(arm))
    effects = []
    if arm:
        kinds = gs.DEV if r['event'][0] == 'C' else gs.DEV + TEST
        for kind in kinds:
            for side in 'lr':
                b = change(x, kind, side, 6800000 + 2*int(r['seq']) + int(r['camera']=='video2'))
                v = diagnose(b)['vote']
                w = ge.flag(b, v)
                if v and v != w:
                    raise ValueError('nonmonotonic overlay')
                effects.append((kind, side, v, w))
    return record, effects


def dispatch():
    rows = gs.d_rows()
    combined = rows + [dict(r, seq=int(r['seq'])) for r in gs.prior() if r['event'][0] == 'C']
    with ProcessPoolExecutor(max_workers=3) as pool:
        return list(pool.map(analyze, combined, chunksize=40))


def main():
    data = dispatch()
    for name in ['C', 'D', 'Dother', 'D1', 'D2', 'D0']:
        selected = [(r, p) for r,p in data if r['event'].startswith(name)]
        n = len(selected)
        print(name, n, 'old1, old2, added, probe', sum(r['old']==1 for r,_ in selected),
              sum(r['old']==2 for r,_ in selected), sum(r['added'] for r,_ in selected),
              sum(r['probe'] for r,_ in selected))
        if name == 'D':
            for k in gs.DEV + TEST:
                cases = [(a,b) for r,p in selected if r['candidate']==0 for kind,side,a,b in p if kind==k]
                print(k,len(cases),'old2, new2, miss',sum(a==2 for a,b in cases),sum(b==2 for a,b in cases),sum(b==0 for a,b in cases))


if __name__ == '__main__':
    main()
