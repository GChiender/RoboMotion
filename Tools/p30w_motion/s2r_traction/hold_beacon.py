"""Independent mock anchor delivering a delayed, coarse map-frame sample. Only vetoes decisions."""
from concurrent.futures import ProcessPoolExecutor
import math,sys
from pathlib import Path
from unittest.mock import patch
from . import hold_run as sim
from .hold_run import Monitor,ROOT,gc,sha,write,read,require
from .hold_check import one,export

DESIGN=ROOT/'unit_tests/task_p30w_s2r_traction/hold/beacon.md'
MODES=('normal','odometry_bias','anchor_loss','common_bias')


class Check:
    def __init__(self):
        self.history={}
        self.first=self.last=None
        self.latest=None
        self.fault=None

    def observe(self,t,xy,packet):
        if self.fault:return self.fault
        if self.first is None:self.first=t
        self.history[t]=xy
        self.history.pop(t-240,None)
        if packet is not None:
            at,x,y=packet
            if (not math.isfinite(x) or not math.isfinite(y) or type(at) is not int or at>t
                    or t-at>200 or at not in self.history or self.last is not None and at<=self.last):
                self.fault='anchor_invalid'
            else:
                self.last=at
                self.latest=math.dist((x,y),self.history[at])
                if self.latest>.02:self.fault='anchor_disagreement'
        if not self.fault and t-(self.last if self.last is not None else self.first)>200:
            self.fault='anchor_stale'
        return self.fault


def worker(args):
    root,scene,model,kind,mark=args
    folder=root/(model+'_'+kind)
    folder.mkdir()
    # Separate simulated physical transducer. An observation is delivered only when its delay has elapsed.
    tick=-3200
    queue={}
    check=Check()
    channel=[]
    sample=sim.packet
    def deliver(w):
        nonlocal tick
        tick+=20
        if tick%100==0 and not(kind=='anchor_loss' and tick>=5000):
            global_x,global_y=map(float,w.data.qpos[:2])
            if kind=='common_bias' and tick>=5000:global_x+=.065*min(1.,(tick-5000)/3000)
            queue[tick+100]=(tick,round(global_x,2),round(global_y,2))
        return sample(w)

    class Redundant(Monitor):
        def observe(self,t,xy,gz,at,gyro_at):
            super().observe(t,xy,gz,at,gyro_at)
            message=queue.pop(t,None)
            anomaly=check.observe(t,xy,message)
            if anomaly:self.trip(anomaly)
            if message is not None or anomaly:
                channel.append(dict(ms=t,stamp=message[0] if message else None,
                        x=message[1] if message else None,y=message[2] if message else None,
                        last_valid_stamp=check.last,delta_m=check.latest,issue=anomaly))

    mode='drift' if kind in ('odometry_bias','common_bias') else 'clean'
    with patch.object(sim,'Monitor',Redundant),patch.object(sim,'packet',deliver):
        e=sim.simulate(scene,'up2',model,12,True,mark,mode,folder)
    write(folder/'anchor.json',channel)
    return dict(**e,anchor=sha(folder/'anchor.json'),scenario=kind,model=model)


def score(root,scene,mark,entries):
    rows=[];answers=[]
    for e in entries:
        folder=root/'beacon'/Path(e['trace']).parent
        require(sha(folder/'anchor.json')==e['anchor'],'anchor log')
        r,receipts,_=one((root,'beacon',e,scene,mark))
        kind=e['scenario']
        for item in [r,*receipts]:item['scenario']=kind
        rows.append(r);answers.extend(receipts)
        print(r['model'],kind,r['strict'],r['invalid_ms'],r['review_ms'],r['accepted'],r['false_accept'],flush=True)
    return rows,answers


def run(root):
    out=root/'beacon'
    out.mkdir()
    scene=gc.unseen()[2]
    mark=read(root/'plan.json')['marks']['up2_P39']
    write(out/'plan.json',dict(program=sha(Path(__file__)),protocol=sha(DESIGN),cases=MODES,
            model='second quantized anchor, independent except common_bias',interval_ms=100,delay_ms=100,
            position_quantum_m=.01,maximum_age_ms=200,maximum_disagreement_m=.02,source=sha(root/'plan.json')))
    with ProcessPoolExecutor(max_workers=6) as pool:
        entries=list(pool.map(worker,[(out,scene,model,kind,mark)
                for model in ('sr9','fit1') for kind in MODES]))
    write(out/'runs.json',entries)
    rows,answers=score(root,scene,mark,entries)
    export(out/'锚点对照.csv',rows)
    export(out/'回执.csv',answers)


if __name__=='__main__':run(Path(sys.argv[1]))
