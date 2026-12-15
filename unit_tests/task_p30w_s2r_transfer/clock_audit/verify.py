"""Independent replay check of archived control times and wheel phases, with no I/O to a robot."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json
import sys
import numpy as np

MS = 1_000_000
TICK = 500_000
RAW = '3978e0e4ef2d33b19a8e32d244b78d5cfaa6a63dd1c67488b0e8f7a3b0753dcc'


def reads(t, joint, imu):
    # The first lookup cannot ask for a sample preceding the steady initial state.
    return max(0, t-joint), max(0, t-imu)


def source(t, delay):
    # Zero-based 10ms slot carrying held command; -1 means last command of warmup.
    return (t - 3 - delay) // 20


def same(actual, expected, label):
    np.testing.assert_array_equal(actual, expected, err_msg=label)


def driver(z, u, expected, params):
    """Independent loop: actual MJ time, tick-indexed sensor history and delayed command queue."""
    import mujoco as mj
    from s2r.native import World, Modes
    w = World()
    w.actor = Modes(w)
    w.model.dof_armature[w.vi[:4]] = .59
    w.model.dof_damping[w.vi[-4:]] = 1.
    w.reset()
    for _ in range(80):
        w.step([0., 0., 0.])
    d = w.data
    assert abs(d.time-1.6) < 1e-9 and w.model.opt.timestep == .0005
    assert list(w.actor.driver.walk.names) == list(z['axis_names'])
    joint, imu, lag = params
    hip = 8 if lag == -1 else lag
    other = 0 if lag == -1 else lag
    started = d.time
    issued = {-1: w.previous.copy()}
    history, states, log, actual = {}, [], [], []
    for t in range(len(u) * 20):
        clock = round((d.time-started)*2000)
        assert clock == t
        sample = (d.qpos[w.qi], d.qvel[w.vi], d.qvel[3:6].copy(), w.gravity())
        history[t] = sample
        history.pop(t-11, None)
        if t % 40 == 0:
            states.append(np.concatenate((d.qpos[:7], d.qvel[3:6], sample[0], sample[1])))
        if t % 20 == 3:
            k = t//20
            if expected[k]:
                a,b = reads(clock, joint, imu)
                pos,vel = history[a][:2]
                gyro,down = history[b][2:]
                cmd = w.actor.step(gyro, down, pos, vel, [0., 0., u[k]])
                log.append([clock, a, b])
            else:
                cmd = issued[k-1]
            issued[k] = cmd
            actual.append(cmd)
        matrix = issued[source(t, other)]
        if hip != other:
            matrix = matrix.copy()
            matrix[:4] = issued[source(t, hip)][:4]
        q, dq, ff, kp, kd, effort = matrix.T
        limit = np.minimum(effort, w.limit)
        torque = ff + kp*(q-sample[0]) + kd*(dq-sample[1])
        d.ctrl[w.ai] = np.clip(torque, -limit, limit)
        mj.mj_step(w.model, d)
    assert not any(x.number for x in d.warning)
    assert abs(d.time-started-.01*len(u)) < 1.e-8
    same(log, z['sensor_tick'], 'simulation clock')
    same(actual, z['sim_mit'], 'MIT, including non-updating slots')
    same(states, z['sim'], 'all 42 outputs')
    return len(states)*40


@lru_cache(maxsize=4)
def kernel(n):
    bins = np.arange(1311, 5243)
    freq = 50*bins/65536.
    seconds = np.arange(n)*.02
    return freq, np.exp(-2j*np.pi*np.outer(freq,seconds))


def independently_measure(x):
    """DFT by matrix multiplication, then local unwrapped increments from window-to-window ratios."""
    n=len(x)
    freq,dft=kernel(n)
    x=x-x.mean(0)
    hz=freq[np.abs(dft @ (x*np.hanning(n)[:,None])).argmax(0)]
    out=[]
    full_t=np.arange(n)/50
    centers=np.arange(50,n-51,25)
    phasor=[]
    for i in centers:
        sl=slice(i-50,i+51)
        w=np.hanning(101)
        y=x[sl]-np.average(x[sl],axis=0,weights=w)
        c=(w[:,None]*y*np.exp(-2j*np.pi*np.outer(full_t[sl],np.tile(hz[:4],2)))).sum(0)
        assert np.min((2*abs(c)/w.sum())/np.sqrt(np.average(y*y,axis=0,weights=w))) >= .25
        phasor.append(c[4:]/c[:4])
    phasor=np.asarray(phasor)
    change=np.rad2deg(np.angle(phasor[1:]/phasor[:-1]).sum(0))
    return np.column_stack((hz[:4],hz[4:],change,np.full(4,(centers[-1]-centers[0])/50)))


def checkrow(raw, folder, row, rerun):
    from s2r_cycle.policy_rebuild import profile
    n=row['split']
    params=row['params']
    edges=raw['turn_command_board_ns'][n*2:n*2+2]
    board=np.arange(edges[0,0]-200*MS,edges[1,1]+1500*MS,20*MS)
    slots=np.arange(3,len(board)*40,20)
    tick=board[0]+slots*TICK
    request=raw['cmd'][np.searchsorted(raw['cmd_board_ns'],tick)-1]
    assert not request[:,:2].any()
    u=profile(request[:,2])
    mode=(u*u>.05)
    send=np.zeros(len(mode),bool)
    prev=-2
    for i in range(len(mode)):
        if i-prev==2 or mode[i]!=mode[i-1]:
            send[i],prev=True,i
    with np.load(folder/row['trace']) as archive:
        z=dict(archive)
    if params==[1,7,-1]:
        base=('first','second')[n]+'_0_0.59_1.0_0.0_0.0.npz'
        with np.load(folder.parents[1]/'周期复核'/'整形与步频'/base) as old:
            assert set(old.files)==set(z)-{'sensor_tick'}
            for k in old.files:same(old[k],z[k],k)
    for k,x in [('board',board),('tick_ns',tick),('filtered',u),('fired',send)]:
        same(z[k],x,k)
    same(z['sensor_tick'],[[t,*reads(t,*params[:2])] for t in slots[send]],'samples')
    names=list(z['axis_names'])
    idx=[names.index(a) for a in raw['joint_names']]
    ref=raw['state'][np.searchsorted(raw['state_board_ns'],board,side='right')-1]
    err=z['sim'][:,[i+10+(16 if j%4==3 else 0) for j,i in enumerate(idx)]]-ref[:,np.arange(16),(np.arange(16)%4==3).astype(int)]
    rms=np.mean(err**2,axis=0)**.5
    np.testing.assert_allclose(rms,row['per_axis_rmse_rad_or_rad_s'],atol=1e-12,rtol=0)
    assert row['pass_count']==sum(rms<=np.tile([.02,.02,.02,.15],4))
    sim=z['sim'][:,26+np.asarray(idx[3::4])]
    max_error=0.
    for (a,b),tag in zip(edges,('left','right')):
        mask=(board>=a+1000*MS)&(board<b-1000*MS)
        x=np.column_stack((ref[mask,3::4,1],sim[mask]))
        real=independently_measure(x)
        logged=np.array([[v[k] for k in ('real_hz','sim_hz','shift_deg','span_s')] for v in row[tag]])
        np.testing.assert_allclose(real,logged,atol=1e-9,rtol=0)
        max_error=max(max_error,abs(real-logged).max())
    steps=driver(z,u,send,params) if rerun else 0
    print(row['trace'],'frames',len(board),'updates',send.sum(),'steps',steps,
          'phase_max_diff',round(max_error,12),'pass',row['pass_count'],flush=True)



def alias_interval(send, state):
    # The exact range yielding the same first sample index i+3 for EVERY send.
    i=state.searchsorted(send)
    return max(state[i+2]-send), min(state[i+3]-send)


def evidence(raw, plan, scores):
    y,x = raw['target'],raw['state']
    t,r,imu = (raw[c+'_board_ns'] for c in ['target','state','imu'])
    updates=np.flatnonzero(np.any(y[1:,:,:2]!=y[:-1,:,:2],axis=(1,2)))+1
    spans=[]
    rows=plan['first']+scores['evidence']
    assert len(rows)==4
    for (a,b),record in zip(raw['turn_command_board_ns'],rows):
        k=updates[(t[updates]>=a+1000*MS)&(t[updates]<b-1000*MS)]
        times=t[k]
        assert len(k)==record['n']
        i=r.searchsorted(times)
        assert np.median(times-r[i-1])/MS==record['joint_ms']
        assert np.median(times-imu[imu.searchsorted(times)-2])/MS==record['imu_ms']
        du=(y[k,:,:3]-y[k-1,:,:3])
        inp=du[:,:,0]*y[k,:,3]+du[:,:,1]*y[k,:,4]+du[:,:,2]
        for off in (4_500_000,5_000_000,6_000_000):
            same(r.searchsorted(times+off),i+3,'aliased feedback index')
        for kind,col in [('effort',2),('velocity',1)]:
            for j,v in enumerate(record[kind]):
                ref=inp[:,j]
                slopes=[]
                for shift in range(10):
                    dv=x[i+shift,j,col]-x[i+shift-1,j,col]
                    slopes.append(np.dot(dv,ref)/np.dot(ref,ref))
                np.testing.assert_allclose(slopes,v['response'],atol=1.e-12,rtol=0)
                peak=np.argmax(slopes)
                assert peak==v['offset']
                assert v['ms']==np.median(r[i+peak]-times)/MS
                if kind=='effort':
                    assert peak==3
        spans.append(alias_interval(times,r))
        print('window',len(k),'ticks',spans[-1],'peak_ms',record['effort'][0]['ms'])
    print('intersection_ns',max(x[0] for x in spans),min(x[1] for x in spans))


def audit(path, folder):
    assert sha256(path.read_bytes()).hexdigest()==RAW
    with np.load(path) as archive:
        raw=dict(archive)
    frozen=(folder/'frozen.json').read_bytes()
    fit=json.loads(frozen)
    scores=json.loads((folder/'scores.json').read_text())
    assert sha256(frozen).hexdigest()==scores['first_sha']
    plan=json.loads((folder/'plan.json').read_text())
    root=Path(__file__).resolve().parents[3]/'Tools/p30w_motion'
    assert sha256((root/'s2r_transfer/timed.py').read_bytes()).hexdigest()==plan['script']
    assert sha256((root/'s2r_cycle/reclock.py').read_bytes()).hexdigest()==plan['reference']
    assert plan['source']==RAW
    evidence(raw,plan,scores)
    rows=fit['first']+scores['second']
    assert len(rows)==12
    assert set(a['trace'] for a in rows)==set(x.name for x in folder.glob('*.npz'))
    assert min((v for v in fit['first'][1:] if v['stable']),key=lambda v:v['comparison'])['params']==fit['selected']
    for row in rows:
        checkrow(raw,folder,row,row['params'][2] in (-1,12))


if __name__=='__main__':
    audit(Path(sys.argv[1]),Path(sys.argv[2]).resolve())
