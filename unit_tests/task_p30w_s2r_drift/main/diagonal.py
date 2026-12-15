"""Post-hoc extrinsic study. Test-local virtual sensor only. No changes to the original navigation checks."""
from unittest.mock import patch
import sys,math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from s2r_drift.run import watch,require,g,load,write,sha
from s2r_drift import recheck as q,audit
from s2r_dispatch.collate import csv_out,read
from s2r_jointloop.land import wrap

original=watch.render
observe=watch.observe
theta=math.pi/4
rotation=np.array([math.cos(theta/2),0.,0.,math.sin(theta/2)])


def render(scene,at,pose,seed):
    changed=pose.copy()
    g.mj.mju_mulQuat(changed[3:],pose[3:],rotation)
    return original(scene,at,changed,seed=seed)


def diagonal(now,gate,frame,prior):
    stamp,digest,r=observe(now,gate,frame,[*prior[:2],wrap(prior[2]+theta)])
    if r['yaw_rad'] is not None:
        r['yaw_rad']=wrap(r['yaw_rad']-theta)
    return stamp,digest,r


def trial(job):
    with patch.object(watch,'render',render),patch.object(watch,'observe',diagonal):
        return q.run(job)


def verify(job):
    out,maps,cam,part,entry=job
    r=entry['row']
    f=out/entry['trial']/r['folder']
    with np.load(f/load(f/'result.json')['name']/'trace.npz') as z,np.load(f/'monitor.npz') as monitor:
        t,stamp,*prior=monitor['stamps'][0]
        frame=render(maps[r['site']],int(stamp),z['warm'][0,:7],871)
        require(np.array_equal(frame['depth_mm'],monitor['depth'][0]),'projection')
        hit=diagonal(int(t),watch.GeometryGate(maps[r['site']]),frame,prior)[2]
        require(hit['safe_to_continue'] and min(hit['x_support'],hit['y_support'])>=8,'weak first scan')
        if entry['ms']:
            j=entry['ms']//20
            require(not np.any(z['command'][j:]) and not np.any(z['requested'][j:]),'post alert')
    with patch.object(watch,'observe',diagonal):
        result=audit.check(job)[0]
    result.update(nx=hit['x_support'],ny=hit['y_support'])
    return result


def main(data,src,cam,base,out):
    g.d.offline()
    q.s.NOISE,noise=q.s.idle(data)
    q.s.m.parent.route.original(cam)
    maps=load(src/'全部地图.json')
    jobs=[(r['site'],'DW',r['model'],r['scenario']) for r in read(base/'check.csv') if not r['onset']]
    require(len(jobs)==len(set(jobs))==16,'all preflight refusals')
    out.mkdir()
    write(out/'design.json',dict(posthoc=True,jobs=jobs,script=sha(Path(__file__)),mount_deg=45,
          layout=sha(src/'全部地图.json'),selection=sha(base/'check.csv'),noise=noise))
    for c in ('common','common_slow'):
        folder=out/c/'common'/'bounded'
        (folder/'DW'/'ramp').mkdir(parents=True)
        write(folder/'地图.json',{k:v for k,v in maps.items() if k<'P81'})
    with ProcessPoolExecutor(8) as pool:
        rows=list(pool.map(trial,[(out,cam,*v) for v in jobs]))
        write(out/'runs.json',rows)
        results=list(pool.map(verify,[(out,maps,cam,'持续检查',r) for r in rows]))
    csv_out(out/'check.csv',results)
    print(len(results),sum(bool(r['onset']) for r in results),sum(r['reason']=='inertial_motion' for r in results))
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
