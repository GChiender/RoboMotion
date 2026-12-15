"""Independent time/pose reconciliation for every saved control and receiver tick."""
from pathlib import Path
import numpy as np
from .pixels import ROOT, DEST, SRC, JOBS, MS, require, read, sha
from s2r_continuum.core import save


def compare(pose, obs, gyro):
    """At t the decision sees the end state of t-20 ms. At zero use the final warm state."""
    n = len(obs)
    require(n > 0 and pose.shape == (n,7) and obs.shape == (n,20) and gyro.shape == (n,5)
            and np.array_equal(obs[:,0], np.arange(n)*20) and np.array_equal(gyro[:,0],obs[:,0])
            and np.array_equal(gyro[:,1]+5,obs[:,0]), 'gyro timestamp or size')
    q = pose[:,3:7]
    require(np.max(abs(np.linalg.norm(q,axis=1)-1)) < 1e-9, 'quaternion')
    w,x,y,z = q.T
    heading = np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    xy = np.max(abs(pose[:,:2]-obs[:,2:4]),axis=0)
    yaw = np.max(abs(np.angle(np.exp(1j*(obs[:,4]-heading)))))
    spin = np.max(abs(gyro[:,4]-obs[:,5]))
    require(max(xy)<=5.00001e-7 and yaw<=5.00001e-6 and spin<=5.00001e-6,
            'pose or angular velocity beyond log precision')
    return dict(ticks=n,max_x_m=float(xy[0]),max_y_m=float(xy[1]),
                max_yaw_rad=float(yaw),max_gyro_rad_s=float(spin))


def track(obs,g,pairs):
    """The receiver latches odometry at capture time, even when delivered after handoff."""
    taken = ((pairs[:,2]+20*MS-1)//(20*MS))*20
    given = ((pairs[:,4]+20*MS-1)//(20*MS))*20
    n = int(np.sum(given<=len(obs)*20))
    k = taken[:n]//20
    require(len(g) == n and n > 0 and k.min()>=0 and k.max()<len(obs), 'receiver count')
    expected = np.c_[given[:n],pairs[:n,0]-1,taken[:n],obs[k,2:4],np.cumsum(obs[:,5]*.02)[k]]
    require(np.array_equal(expected,g[:,:6]), 'receiver odometry or timestamp')
    return n


def inspect(row):
    arm, site = row['arm'],row['site']
    trace = ROOT/row['source']
    raw, = (SRC/arm/site).rglob('camera.npz')
    received = raw.with_name('unified.npz')
    bus = trace.parent.parent/'async.npz'
    require(sha(trace)==row['trace_sha'] and sha(bus)==row['bus_sha'] and sha(raw)==row['clock_sha'],
            'source changed')
    with np.load(trace) as t, np.load(bus) as a, np.load(raw) as z, np.load(received) as r:
        obs = t['observations']
        states = np.vstack([t['warm'][-1,:7],t['plant'][:-1,:7]])
        matched = compare(states,obs,a['gyro'][159:-1])
        count = track(obs,r['received'],z['pairs'])
    require(matched['ticks']==int(row['trajectory_ticks']) and count==int(row['delivered']),
            'different trajectories')
    return dict(arm=arm,site=site,**matched,received=count,receiver_sha=sha(received),
                trace_sha=row['trace_sha'],bus_sha=row['bus_sha'],clock_sha=row['clock_sha'])


def main():
    out = DEST/'正式'
    rows = read(out/'逐场.csv')
    require([(row['arm'],row['site']) for row in rows]==JOBS, 'incomplete batch')
    results = [inspect(row) for row in rows]
    save(out/'全轨迹.csv',results)
    print(len(results),sum(r['ticks'] for r in results),sum(r['received'] for r in results),
          {key:max(r[key] for r in results) for key in results[0] if key.startswith('max_')})


if __name__ == '__main__':
    main()
