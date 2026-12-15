"""Simulated reference watchdog. Operates on pose availability at dispatch time."""
from pathlib import Path
import sys,json
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
from . import pose_sim as sim,pose_drift as drift,pose_gap as gap
from .pose_check import receipt
from s2r_rgb.inputs import sha,write,require
from s2r_rgb.unseen import unseen

PLANS=[('long',60),('long',120),('normal',60),('single',120),('every2',120)]


class Monitor:
    def __init__(self,limit):
        require(limit in (60000,120000),'invalid timeout')
        self.limit=limit
        self.last=0
        self.now=-1
        self.trip=None

    def observe(self,ms,available):
        require(ms>self.now and ms%200==0,'unexpected dispatch time')
        self.now=ms
        if ms//20 in available:self.last=ms
        if self.trip is None and ms-self.last>=self.limit:self.trip=ms
        return self.trip is None


def run_one(args):
    root,scene,mode,schedule,seconds=args
    policy=schedule+str(seconds)
    folder=root/policy/mode
    monitor=Monitor(1000*seconds)
    sid=scene['id']
    seed=20261212+int(sid[1:])
    class Delivery(drift.Stream):
        def anchor(self,q,tick):
            obs=super().anchor(q,tick)
            if obs is not None and schedule!='normal' and not gap.keep(schedule,tick//drift.PERIOD):
                return None
            return obs
    sensor=Delivery(seed,True)
    class Monitored(sim.Dispatch):
        def tick(self,t_ms,stopped,**kw):
            valid=monitor.observe(t_ms,sensor.references)
            kw['pose_ok']=valid and kw.get('pose_ok',True)
            result=super().tick(t_ms,stopped,**kw)
            return dict(result,reference_ok=valid,reference_age_ms=t_ms-monitor.last)
    sign=1 if mode.endswith('plus') else -1
    with patch.object(sim,'Dispatch',Monitored),patch.object(sim,'pose_at',sensor.observe):
        r=sim.trial(scene,folder,drift.LAG,sign,calibrate=drift.estimator(sensor.references))
    source=folder/(sid+'.json')
    z=folder/(sid+'.npz')
    info=json.loads(source.read_text())
    events=info['events']
    with np.load(z) as samples:
        plant=samples['plant']
        est=samples['estimate']
        scores=[receipt(e,info['tasks'],plant,est) for e in info['feedback'] if e['accepted']]
        fail=sum(e['status']!='valid' for e in scores)
        stop=None
        movement=None
        if monitor.trip is not None:
            j=monitor.trip//20
            after=[e for e in events if e['ms']>=monitor.trip]
            require(all(not e['permit'] and e['status']=='REVIEW' for e in after)
                  and not any(e['accepted'] and e['ms']>=monitor.trip for e in info['feedback'])
                  and np.all(samples['requested'][j:]==0),'permission after expiration')
            if after[-1]['stop']:
                stop=min(e['ms']-monitor.trip for e in after if e['stop'])
            movement=float(np.linalg.norm(plant[j:,0:2]-plant[j-1,0:2],axis=1).max())
    result=dict(policy=policy,mode=mode,id=sid,seed=seed,trip=monitor.trip,stop_after_ms=stop,
        displacement_m=movement,accepted=len(scores),false=fail,complete=r['complete'],reason=r['reason'],
        collision=r['collision'],truth_complete=bool(r['estimated_pass'] and not fail),path_trip=r['trip_ms'],
        contact_issue=r['contact_issue'],references=sensor.references,decision=sha(source),trajectory=sha(z))
    print(policy,mode,sid,monitor.trip,stop,fail,r['reason'],flush=True)
    return result


def run(previous,root):
    plan=json.loads((previous/'plan.json').read_text())
    for name,expected in plan['code'].items():
        require(sha(Path(__file__).with_name(name))==expected,'source change')
    root.mkdir()
    write(root/'plan.json',dict(previous=str(previous.resolve()),sha256=sha(previous/'runs.json'),
        code=sha(Path(__file__)),policy=PLANS,lag_ticks=drift.LAG,period_ticks=drift.PERIOD))
    tasks=[]
    for schedule,sec in PLANS:
        for mode in gap.MODES:
            (root/(schedule+str(sec))/mode).mkdir(parents=True)
            tasks.extend((root,scene,mode,schedule,sec) for scene in unseen())
    with ProcessPoolExecutor(max_workers=10) as pool:
        results=list(pool.map(run_one,tasks))
    write(root/'runs.json',results)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
