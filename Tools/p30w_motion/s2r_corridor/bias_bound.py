"""Worst horizontal direction bracket for residual tilt after the warm calibration."""
import sys
from pathlib import Path
import numpy as np
from .bias_math import replay, literal
from .bias_run import read, noise, table, check, sha


def project(world, radians, d):
    xy = world[:, :2]
    delta = world[:, 2] * np.sin(radians) - (xy @ d) * (1 - np.cos(radians))
    return xy + delta[:, None] * d


def witness(t, world, measured, cap, d):
    profile = np.clip(t/6000, 0., 1.)
    changed = project(world, np.deg2rad(profile*cap), d)
    return measured + (changed - world[:, :2])


def bracket(t, active, zero, world, measured):
    """Safe lower bound by triangle inequality. Constructive upper bound by one window."""
    i = np.arange(len(t))
    start = np.maximum.accumulate(np.where((t>=0) & active, i, -1))
    stop = np.maximum.accumulate(np.where(~zero, i, -1))
    available = np.flatnonzero(i-np.maximum.accumulate(np.where(start<=stop,i,-1)) >= 20)
    offset = measured[(t < 0) & (t >= -1000)].mean(axis=0)
    check(np.linalg.norm(offset)<=.1, 'offset')
    def total(a):
        s = np.cumsum(a,axis=0)
        return .02*(s[available]-s[available-20])
    baseline = total(measured-offset)
    length = np.linalg.norm(baseline, axis=1)
    vertical = total(world[:,2])
    vertical_abs = total(np.abs(world[:,2]))
    plane = total(np.linalg.norm(world[:,:2], axis=1))
    check(length.max() < .02, 'baseline alert')
    full = t[available-19] >= 6000
    def solve(bounded):
        lo, hi = 0., 1.
        def impulse(deg):
            rad = np.deg2rad(deg)
            extra = plane * (1.-np.cos(rad))
            if bounded:
                return length + vertical_abs*np.sin(rad) + extra
            return np.where(full, length + vertical*np.sin(rad) - extra, -1.)
        check(impulse(hi).max() > .02, 'range')
        for _ in range(31):
            mid = (lo+hi)*.5
            if impulse(mid).max()>.02:
                hi = mid
            else:
                lo = mid
        return lo, hi, np.argmax(impulse(hi))
    low, _, _ = solve(True)
    _, high, k = solve(False)
    d = baseline[k]/length[k] if length[k] else np.array([1.,0.])
    return low, high, d, int(available[k])


def main(source, archived, out):
    check(sha(source)==read(archived/'冻结.json')['source'], 'source')
    live = noise(source)[0]['live']
    rows = []
    for number,rec in enumerate(read(archived/'结果.json')):
        if rec['trial']!='normal':
            continue
        root = archived/'normal'/rec['row']['folder']
        check(sha(root/'inertial.npz')==rec['digest'] and sha(root/'watch.npz')==rec['gate'],'archive')
        with np.load(root/'inertial.npz') as a, np.load(root/'watch.npz') as b:
            measures = a['measure']
            holds = b['record'][:,1]>0
        for name,packet in zip(('A','B','AB','BA'),live+[np.vstack(live),np.vstack(live[::-1])]):
            for shift in range(0,71,14) if len(name)==1 else (0,):
                start = shift*50
                m = min(len(measures),len(packet)-start)
                t = measures[:m,0].astype(int)
                active, zero = measures[:m,1]>0, holds[:m]
                world = measures[:m,2:5]
                measured = world[:,:2]+packet[start:start+m]
                check(replay(t,active,zero,measured)==(None,None),'natural alarm')
                lo,hi,d,k = bracket(t,active,zero,world,measured)
                r = dict(id='持续检查'+str(number),site=rec['row']['site'],model=rec['row']['model'],
                         stream=name,shift_s=shift,end_ms=t[-1],lower_deg=lo,upper_deg=hi,
                         x=d[0],y=d[1],window_ms=t[k])
                for c,cap in [('witness',hi+1.e-6),('0125',.125),('015',.15)]:
                    v=witness(t,world,measured,cap,d)
                    e=replay(t,active,zero,v)
                    if c=='witness' or e[0] is not None:
                        check(e==literal(t,active,zero,v),'Track')
                    r[c+'_ms']=e[0]
                check(r['witness_ms'] is not None and r['witness_ms']<=t[k], 'witness')
                rows.append(r)
    table(out/'方向界限.csv',rows)
    for name in ('A','B','AB','BA'):
        selected=[r for r in rows if r['stream']==name]
        print(name,len(selected),min(r['lower_deg'] for r in selected), min(selected,key=lambda r:r['upper_deg']),
              *(sum(r[k+'_ms'] is not None for r in selected) for k in ('0125','015')), flush=True)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
