"""Only the world generator and recording duration change. The controller stays sealed."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from math import cos, sin
from pathlib import Path
import sys
from unittest.mock import patch

from s2r_sweep import study
from s2r_watch import phase
from patrol30.route import clear

HERE = Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_coast/lead'
OLD = study.OLD.parent/'起点与转向01'
SHA = '19e528d36f817384cee5c127f99d5f30a41761675b7e42fb69d3d1112daad548'
SITES = ('S601','S602','S617','S618')
KIND = {1:'avoid_right', -1:'avoid_left'}
SPEEDS = (.2,.25,.3,.35,.4,.6,.8,1.25)
require,sha = study.require,study.sha
original_cross = study.field.cross


def distance(t, v, profile):
    if profile=='fixed':
        return t*v
    require(profile=='ramp' and 0<v<.8,'profile')
    a = max(0.,t-.45/v)
    b = min(.8-v,a)
    return t*v+.5*b*b+(.8-v)*(a-b)


def position(anchor, t, speed, profile, side=1):
    if anchor is None or t<0:
        return None
    a = distance(t/1000.,speed,profile)
    if a>2.7+1.e-12:
        return None
    return world_xy(anchor,(a-1.35)*side)


def world_xy(anchor, across):
    x,y,h = anchor
    return x+1.4*cos(h)-across*sin(h), y+1.4*sin(h)+across*cos(h)


def cross(c, origin, age):
    if c['lead']=='original':
        return original_cross(c,origin,age)
    if origin is None or not c['target']:
        return None
    return position(c['anchor'],age-c['start'],c['velocity'],c['lead'],c['side'])


def design():
    out = []
    for s in SITES:
        for side,k in KIND.items():
            for mode,start,speeds in [('original',0,(0.,)),('fixed',8104,SPEEDS),
                                      ('fixed',8085,(.3,.4)),('fixed',8123,(.3,.4)),
                                      ('ramp',8104,(.2,.25,.3))]:
                for v in speeds:
                    out.append(dict(trial=f'{s}_{k[6:]}_{mode}_{start}_{round(100*v):03d}',site=s,
                                    side=side,kind=k,profile=mode,onset=start,velocity=v,
                                    limit_ms=14000 if mode=='original' else 26000))
    return out


@lru_cache(maxsize=1)
def settings():
    require(sha(OLD/'SHA256SUMS')==SHA,'previous seal')
    cfg,model = study.design(True)
    require(cfg==study.load(OLD/'宽带/设计.json'),'previous setup')
    return cfg,model


def setup(job,cfg):
    site,key = job['site'],job['kind']
    c = cfg['conditions'][key][site]
    require(c['side']==job['side'] and c['distance']==1.4 and c['target'] and not c['wide'],'source')
    a = c['anchor']
    require(clear(cfg['maps'][site],world_xy(a,-1.35),world_xy(a,1.35),.14),'no passage')
    onset = job['onset'] or c['at']+c['start']
    return dict(c,lead=job['profile'],velocity=job['velocity'],start=onset-c['at'])


def simulate(args):
    dest,j = args
    folder = dest/j['trial']
    cfg,model = settings()
    site,key = j['site'],j['kind']
    c = setup(j,cfg)
    sim = study.runs.sim
    trial = sim.trial
    def short(args):
        require(args[-1]==900000,'original horizon')
        # A normal route reads the last gyro before breaking out. A time cut has
        # no subsequent update. Take only that held measurement, never another tick.
        last = {}
        class Capture(sim.Sensors):
            def update(self,t,w,*args):
                last.update(world=w,clock=self.bus,t=t)
                return super().update(t,w,*args)
        with patch.object(sim,'Sensors',Capture):
            result = trial((*args[:-1],j['limit_ms']))
        end = j['limit_ms']
        if last['t']==end-20:
            gyro = last['clock'].gyro
            require(gyro[-1][0]==end-20,'terminal sample')
            gyro.append((end,end-5,*map(float,last['world'].aged[0])))
        return result
    study.runs.e.previous.sim.tx.prepare(folder/key/'lookout/mask/alert',cfg['maps'])
    # All patches are process-local. No controller receives the new fixture fields.
    with patch.dict(cfg['conditions'][key],{site:c}),patch.object(sim,'trial',short),\
         patch.object(phase,'MS',j['limit_ms']),patch.object(study.field,'cross',cross):
        study.job((folder,model,cfg,site,key,'lookout'))
    print('recorded',j['trial'],flush=True)


def launch(dest,n=6,pilot=False):
    require(1<=n<=6,'process count')
    cfg,_ = settings()
    jobs = design()
    require(len(jobs)==len({j['trial'] for j in jobs})==128,'matrix')
    if pilot:
        jobs = jobs[:2]+jobs[13:14]
    for j in jobs:
        setup(j,cfg)
    dest.mkdir(parents=True,exist_ok=False)
    study.write(dest/'冻结.json',dict(inputs=SHA,source=sha(Path(__file__)),plan=sha(HERE/'plan.md'),
                                  jobs=jobs))
    with ProcessPoolExecutor(max_workers=n) as pool:
        list(pool.map(simulate,[(dest,j) for j in jobs]))


if __name__=='__main__':
    launch(Path(sys.argv[1]),int(sys.argv[2]),'pilot' in sys.argv)
