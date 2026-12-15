"""Isolate observation, physical propagation and retrospective labels for P30W yaw windows."""
from pathlib import Path
from unittest.mock import patch
from contextlib import contextmanager
import sys
import numpy as np
from s2r_provenance import drive_run as prior
from s2r_provenance.drive_run import c, ar, BASE, drive
from . import initial as hypothesis
from .initial import NAMES, FORECAST

WORK = c.ROOT/'unit_tests/task_p30w_s2r_mission/initial'
PREVIOUS = 'e3d294ab35ffcbd2f808d5ee4544c82708f488b89aa29c804cb57815ae08cad0'
ESTIMATE = c.s.state.estimate
TAG = dict(train='开发',review='复验')
LABELS = ('wheel_rad_s','leg_rad','gyro_rad_s','tilt_deg','heading_deg')


def configure():
    c.s.au.WORK = c.s.e.SCRATCH = c.s.policy_clock.WORK = WORK


def prefix(raw, at, start, order):
    z = ESTIMATE(raw, at, start, order)
    ts, ti = raw['state_board_ns'], raw['imu_board_ns']
    j = hypothesis.query(ts, at, 4*c.MS)
    k = hypothesis.query(ti, at, 10*c.MS)
    if max(ts[-1], ti[-1]) >= at:
        raise ValueError('prefix')
    data = raw['state'][j][:,order]
    c.require((data[:,:,5]==4096).all() and not data[:,:,6].any(),'joint health')
    z['snapshots'] = (data[:,:,:2], raw['imu'][k], ts[j], ti[k])
    return z


def rotations(par,group):
    z = par['full']
    return ar.rotate(z[:2]), ar.rotate(z[2:4] if group=='C' else z[4:])


def observations(robot, snapshots, par, group):
    joints, imu, ts, ti = snapshots
    B, S = rotations(par,group)
    model = robot.world.model
    scratch = c.mj.MjData(model)
    rotations_xy = []
    values, gaps = [], []
    for state, packet in zip(joints,imu,strict=True):
        sensor = c.mount(ar.transform(packet,S),B)
        scratch.qpos[:3] = 0.
        scratch.qpos[3:7] = sensor[[9,6,7,8]]
        scratch.qpos[robot.world.qi] = state[:,0]
        scratch.qvel[:3] = 0.
        scratch.qvel[3:6] = sensor[3:6]
        scratch.qvel[robot.world.vi] = state[:,1]
        c.mj.mj_fwdPosition(model, scratch)
        xy, velocity, h = drive.constraints(model, scratch, robot.wheel_ids)
        rotations_xy.append(xy)
        values.append(velocity)
        gaps.append(h-h.min())
    values, gaps = np.stack(values),np.stack(gaps)
    xy, v, h = drive.constraints(model,robot.data,robot.wheel_ids)
    for original, derived in [(xy,rotations_xy[0]),(v,values[0]),(h-h.min(),gaps[0])]:
        np.testing.assert_allclose(original,derived,rtol=0,atol=1e-10)
    points, weights = hypothesis.points(values,gaps)
    return dict(values=values, gaps=gaps, weights=weights, xy=xy,
                state_ns=ts, imu_ns=ti, points=points)


@contextmanager
def model(par, group, entries):
    def predictor(*args):
        name = args[-2]
        if name in ('fit1','full'):
            return ar.projected(*args,par,group)
        obs = args[3]
        cold = args[0].last is None

        def initialize(*rest):
            nonlocal cold
            state = BASE(*rest)
            if cold:  # ar.projected establishes gravity before applying the IMU mount.
                cold = False
                return state
            robot = state[0]
            if 'initial' not in obs:
                obs['initial'] = observations(robot,obs['snapshots'],par,group)
                entries.append(obs['initial'])
            x,y = obs['initial']['xy']
            initial = obs['initial']['points'][NAMES.index(name)-2]
            c.require(not robot.data.qvel[:2].any(),'expected zero xy')
            robot.data.qvel[:2] = np.array([[x,-y],[y,x]]) @ initial
            return state

        with patch.object(c.base,'initialize',initialize):
            return ar.projected(*args[:-2],'full',args[-1],par,group)

    with patch.object(c,'predict',predictor), patch.object(c,'NAMES',NAMES), \
            patch.object(c.s.state,'estimate',prefix):
        yield


def trial(job):
    tasks, par = job
    rows = []
    with model(par,tasks[3][0],rows):
        item = c.trial(tasks)
    old, dest = tasks[1:3]
    with np.load(old/item['file']) as before, np.load(dest/item['file']) as now:
        for key in ('start','cutoff','gyro','truth','axes'):
            np.testing.assert_array_equal(before[key],now[key])
        for key in ('sim','mit','normal'):
            np.testing.assert_array_equal(before[key][:,:2],now[key][:,:2])
        c.require(len(rows)==len(now['start']),'observation count')
    file = dest/(item['segment']+'_initial.npz')
    with file.open('xb') as h:
        np.savez_compressed(h,**{k:np.stack([x[k]for x in rows])for k in rows[0]})
    return dict(item,initial=c.sha(file))


def errors(inputs,folder,row,par):
    """Read post-cut IMU and feedback only for retrospective metrics."""
    with np.load(folder/row['file']) as saved:
        z = dict(saved)
    np.testing.assert_array_equal(z['models'],NAMES)
    raw,_ = c.s.state.source(inputs,row['source'])
    at = z['start'][:,None]+20*c.MS*np.arange(1,11)
    order = [list(raw['joint_names']).index(k) for k in z['axes']]
    im = raw['imu'][raw['imu_board_ns'].searchsorted(at,'right')-1]
    fb = raw['state'][raw['state_board_ns'].searchsorted(at,'right')-1]
    np.testing.assert_array_equal(im[:,:,3:6],z['gyro'])
    np.testing.assert_array_equal(fb[:,:,order,:2],z['truth'][:,:,:,:2])
    z['sim'] = hypothesis.forecast(z['sim'])
    wheel,leg,gyro = c.base.errors(z,'sim')
    B,S = rotations(par,row['source'][0])
    q = z['sim'][:,:,1:,3:7]
    pred = c.s.state.speed.rotate(q.reshape(-1,4)[:,[1,2,3,0]]).reshape(*q.shape[:-1],3,3)
    pred[:,1:] = S @ pred[:,1:] @ B
    real = c.s.state.speed.rotate(im[:,:,6:10].reshape(-1,4).astype(float)).reshape(len(q),1,10,3,3)
    down = np.sum(pred[...,2,:]*real[...,2,:],axis=-1)
    tilt = np.arctan2(np.linalg.norm(np.cross(pred[...,2,:], real[...,2,:]),axis=-1),down)
    yaw = lambda R:np.arctan2(R[...,1,0],R[...,0,0])
    heading = np.angle(np.exp(1j*(yaw(pred)-yaw(real))))
    return z,(wheel,leg,gyro,np.degrees(tilt)[...,None],np.degrees(heading)[...,None])


def metrics(data):
    return np.stack([np.sqrt(np.mean(x[:,:,[0,4,9]]**2,axis=(0,3)))for x in data],axis=-1)


def score(inputs,folder,par):
    groups = {}
    records = []
    for row in c.read(folder/'轨迹.csv'):
        _,values = errors(inputs,folder,row,par)
        groups.setdefault(row['source'],[]).append(values)
    for name,parts in groups.items():
        m = metrics([np.concatenate(x)for x in zip(*parts)])
        for j,variant in enumerate(NAMES+FORECAST):
            for k,ms in enumerate((20,100,200)):
                records.append(dict(source=name,model=variant,ms=ms,
                                    **dict(zip(LABELS,m[j,k].tolist()))))
        groups[name] = m
    c.csv_out(folder/'指标.csv',records)
    return hypothesis.decision(np.stack(list(groups.values())))


def settings(inputs,old):
    files = [Path(__file__),Path(hypothesis.__file__),WORK/'plan.md']
    config = prior.settings(inputs,old.parent/'坡度辨识01')
    c.require(c.sha(old/'SHA256SUMS') == PREVIOUS,'prior revision changed')
    config['models'] = list(NAMES+FORECAST)
    config['baseline'] = PREVIOUS
    config['code'].update({str(p.relative_to(c.ROOT)):c.sha(p)for p in files})
    return config


def validate(inputs,old,out):
    config = c.load(out/'冻结.json')
    c.require(config['config']==settings(inputs,old),'locked inputs changed')
    for k,v in config['files'].items():
        c.require(c.sha(out/'开发'/k)==v,'development changed')


def run(inputs,old,out,stage):
    train = stage=='train'
    folder = out/TAG[stage]
    if train:
        out.mkdir()
        config = settings(inputs,old)
    else:
        validate(inputs,old,out)
    folder.mkdir()
    par = c.load(old.parent/'坡度辨识01/冻结.json')['estimate']
    R = c.body.load(inputs[0],'D1L')['R']
    jobs = [((inputs,old/folder.name,folder,n,j,R),par)
            for n in (c.TRAIN if train else c.TEST)
            for j in range(1+int(n.startswith('D')))]
    with c.ProcessPoolExecutor(max_workers=4,initializer=configure) as pool:
        items = list(pool.map(trial,jobs))
    c.require(sum(int(x['n']) for x in items)==(169 if train else 161),'coverage')
    c.csv_out(folder/'轨迹.csv',items)
    outcome = score(inputs,folder,par)
    print(stage,outcome)
    if train:
        c.require(config==settings(inputs,old),'code changes')
        c.write(out/'冻结.json',dict(config=config,scores=outcome,
                files={p.name:c.sha(p)for p in sorted(folder.iterdir())}))
    else:
        c.write(out/'复验.json',dict(scores=outcome,lock=c.sha(out/'冻结.json')))


if __name__=='__main__':
    *files,old,out,stage=sys.argv[1:]
    run(tuple(map(Path,files)),Path(old),Path(out),stage)
