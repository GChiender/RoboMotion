"""Offline time-varying orientation sensitivity on previously sealed sensor sequences."""
import csv
import hashlib
import json
import platform
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy
from scipy.spatial.transform import Rotation
from .bias_math import replay, literal, tilt, classify, first80

LEVELS = (.05, .1, .125, .15, .2, .225, .25, .275, .29, .3, .325, .35, .4, .6, 1., 2.)
SLICES = ((21513, 50861), (50862, 80210))


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_text())


def table(path, rows):
    with path.open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def check(ok, why):
    if not ok:
        raise RuntimeError(why)


def noise(source):
    out = defaultdict(list)
    summary = []
    with np.load(source) as z:
        t, host, sensor, u, dq = (z[k] for k in
            ('raw_imu_send_ns', 'raw_imu_mono_ns', 'raw_imu', 'send_ns', 'dq'))
    for lo, hi in SLICES:
        raw = sensor[lo:hi]
        gyro = np.linalg.norm(raw[:, 3:6], axis=1).max()
        speed = np.abs(dq[np.clip(u.searchsorted(t[lo:hi]), 0, len(u)-1)]).max()
        dt = np.diff(t[lo:hi]) / 1.e6
        check(gyro < .03 and speed < .05 and np.max(abs(dt-5)) < .2, 'idle')
        rotations = Rotation.from_quat(raw[:, 6:])
        fixed = rotations[:200].mean()
        g = rotations.inv().apply([0, 0, 1])
        def angle(a, b):
            return np.rad2deg(np.arccos(np.clip(np.sum(a*b, axis=1), -1., 1.)))
        dev = angle(g, fixed.inv().apply([0, 0, 1]))
        change = angle(g[80:], g[:-80])
        row = dict(start=lo, exclusive=hi, dt_min_ms=dt.min(), dt_max_ms=dt.max(),
                   host_gap_gt20=int((np.diff(host[lo:hi]) > 20000000).sum()),
                   gyro_max=gyro, dq_max=speed, dev_max_deg=dev.max(),
                   diff400_p95_deg=np.percentile(change, 95), diff400_max_deg=change.max())
        for name, ref in [('live', rotations), ('fixed', fixed)]:
            xy = ref.apply(raw[:, :3])[:, :2].reshape(-1, 4, 2).mean(1)
            out[name].append(xy)
            sums = np.vstack((np.zeros(2), np.cumsum(xy-xy[:50].mean(0), axis=0)))
            row[name+'_max_mmps'] = 20*np.linalg.norm(sums[20:]-sums[:-20], axis=1).max()
        summary.append(row)
    return out, summary, (np.diff(t[50860:50863])/1.e6).tolist()


def variants(t, world, n, onset):
    ramp = np.clip((t-200)/2000, 0, 1)
    step = t > (2700 if onset is None else onset)
    for angle in LEVELS:
        for j, axis in enumerate('xy'):
            for sign in (-1, 1):
                direction = ('+' if sign == 1 else '-') + axis
                for mode, profile in [('ramp', ramp), ('step', step), ('constant', 1.)]:
                    yield mode, direction, angle, tilt(world, j, sign*angle*profile)+n
        if onset is not None:
            # Adversarial bound only. Current simulated acceleration is not a deployable input.
            length = np.linalg.norm(world[:, :2], axis=1)
            error = np.minimum(np.arctan2(length, world[:, 2]), np.deg2rad(angle))*step
            proj = length*np.cos(error) - world[:, 2]*np.sin(error)
            yield 'cancel', 'xy', angle, world[:, :2]*(proj/np.maximum(length, 1.e-12))[:, None]+n


def run(source, archived, main, out):
    code = Path(__file__).resolve().parent
    latch = code.parent/'s2r_drift'
    old = read(archived/'冻结.json')
    for name in ('imu.py', 'latch.py'):
        check(sha(latch/name) == old['code'][name], name)
    check(sha(source)==old['source'], 'source')
    packets, static, gaps = noise(source)
    src = dict(data=old['source'], gap_ms=gaps, python=platform.python_version(),
               numpy=np.__version__, scipy=scipy.__version__,
               code={p.name:sha(p) for p in [code/'bias_math.py', Path(__file__),
                      latch/'imu.py', latch/'latch.py']}, indexes={})
    joined = {k:np.vstack(v) for k,v in packets.items()}
    records, results = [], []
    files = [main/'layouts/runs.json', main/'repeat/runs.json', archived/'结果.json']
    for ix in files:
        pack = ix.parent.name
        src['indexes'][pack] = sha(ix)
        for num, wrapper in enumerate(read(ix)):
            rec = wrapper.get('result',wrapper)
            row, category = rec['row'], rec['trial']
            onset = row['onset']
            use = (ix != files[-1] and onset is not None) or category=='normal'
            root = ix.parent/category/row['folder']
            h = read(root/'result.json')
            trace = root/h['name']/'trace.npz'
            for file,expected in [(trace,h['npz']), (root/'result.json',row['source']),
                                  (root/'inertial.npz', rec['digest']), (root/'watch.npz', rec['gate'])]:
                check(sha(file)==expected, str(file))
            with np.load(trace) as z:
                plant = z['plant']
                zero = np.r_[np.ones(160,bool),np.max(abs(z['command']),1)<=1.e-10]
            with np.load(root/'inertial.npz') as z:
                a = z['measure']
            with np.load(root/'watch.npz') as z:
                b = z['record']
            t = np.arange(-159,len(plant)+1)*20
            check(np.array_equal(t,a[:,0]) and np.array_equal(t,b[:,0]) and
                  np.array_equal(zero,b[:,1]), 'timing')
            active = a[:,1]>0
            noise0 = a[:,5:7]
            check(np.allclose(noise0,joined['live'][:len(t)],atol=1.e-12,rtol=0),'noise')
            world = a[:,2:5]
            current = world[:,:2]+noise0
            current[:,0] += a[:,7]
            base = literal(t,active,zero,current)
            check(base[0]==rec['ms'] and base==replay(t,active,zero,current), 'original result')
            cross = first80(plant,onset) if onset else None
            rid = pack+str(num)
            records.append(dict(id=rid, included=int(use), scenario=category, site=row['site'],
                    model=row['model'], surface=row['surface'], end_ms=t[-1], onset=onset,
                    first80_abs_ms=cross, base_ms=base[0], base_reason=base[1], reason=row['reason'],
                    spans_break=int(len(t)>7337), plant_sha=hashlib.sha256(plant.tobytes()).hexdigest(),
                    trace=h['npz'], inertial=rec['digest'], watch=rec['gate'], folder=str(root.relative_to(ix.parent))))
            if not use:
                continue
            check(not a[:,7].any(),'unexpected offset')
            def test(mode, direction, amplitude, values, direct=False):
                event = replay(t,active,zero,values)
                if direct:
                    check(literal(t,active,zero,values)==event, 'Track check')
                ms = event[0]
                lag = ms-onset if onset is not None and ms is not None and ms>onset else None
                results.append(dict(id=rid, scenario=category, mode=mode, direction=direction,
                    level=amplitude, event=classify(event,onset,cross), ms=ms, lag_ms=lag,
                    shift_ms=ms-base[0] if lag and base[0] else None,
                    direct=int(direct), different=int(event!=base)))
            test('original','-',0,current,True)
            for name,pair in packets.items():
                for ordering,stream in [('AB',joined[name]),('BA',np.vstack(pair[::-1]))]:
                    test(name,ordering,0,world[:,:2]+stream[:len(t)], True)
                if onset:
                    check(len(t)<=700,'window length')
                    for side, packet in zip('AB',pair):
                        for block in range(10):
                            start = block*700
                            values = world[:,:2]+packet[start:start+len(t)]
                            test(name+'_block',side,block,values,block==9 and num<5)
            for mode,direction,deg,v in variants(t,world,noise0,onset):
                test(mode,direction,deg,v,num==0 or (deg==.125 and direction=='-x'))
        print(pack,len(records),len(results),flush=True)
    check(len(records)==346 and sum(r['included'] for r in records)==290,'counts')
    table(out/'轨迹.csv',records)
    table(out/'静止.csv',static)
    table(out/'回放.csv',results)
    (out/'输入.json').write_text(json.dumps(src,indent=2,ensure_ascii=False)+'\n')


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
