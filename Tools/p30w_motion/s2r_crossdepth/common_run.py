"""Offline K632 only. No hooks outside the worker, no signal from the scorer."""
from collections import deque
from functools import partial
from hashlib import sha256
from pathlib import Path
import sys,json
from unittest.mock import patch
from .common import Freeze,Gate,CASES

def digest(x):
    return sha256(x.tobytes()).hexdigest()

def worker(args,*,mode,job):
    from s2r_waitstation import scene
    from s2r_lighting.scene import Room
    from s2r_reentry.vision import Wide
    from s2r_jointloop.fusion import Safety
    from s2r_reentry.run import Bus
    from s2r_async.schedule import Calendar
    from s2r_recovery.delivery import Range
    kind,variant=job.split('_')
    f=Freeze(kind)
    g=Gate()
    rgb=Room.frame
    depth=Wide.frame
    upstream=Safety.sample
    submit=Calendar.add
    read=Bus.read
    received=Range.read
    ranges=[]
    def range_input(self,t,current,on=True):
        v=f.range_read(t,current)
        out=received(self,t,v,on)
        ranges.append((t,bool(current),bool(v),bool(out)))
        return out
    n=[0,0,-120]
    payload={}
    captured=[]
    queue=deque()
    monitor=[]
    drops=[]
    def image(name,t,x):
        v=f.frame(name,t,x)
        h=digest(v)
        captured.append((name,t,digest(x),h,f.active(name,t)))
        if name=='front':payload[6+t//100]=h
        elif name=='depth':queue.append((t+80,t,h))
        return v
    def color(self,q,cam,point=None):
        t=n[cam]
        n[cam]+=100
        return image(('front','rear')[cam],t,rgb(self,q,cam,point))
    def wide(self,view,q,x,hidden=False):
        out=depth(self,view,q,x,hidden)
        if hidden:return out
        t=n[2]
        n[2]+=50
        return image('depth',t,out)
    def enqueue(self,row,early=()):
        t=(row[0]-6)*100
        if kind=='expired' and f.active('front',t):
            drops.append(['pair',t])
            return
        return submit(self,row,early)
    def receive(self,t):
        if kind=='expired':
            while self.j<len(self.frames) and self.frames[self.j][2]<=t and f.active('depth',self.frames[self.j][1]):
                drops.append(['depth',self.frames[self.j][1]])
                self.j+=1
        return read(self,t)
    def sample(self,t,visual,clear,beat):
        batch=[]
        while queue and queue[0][0]<=t:
            _,stamp,h=queue.popleft()
            if kind!='expired' or not f.active('depth',stamp):batch.append((stamp,h))
        serial=visual['serial']
        if serial>=6 and serial not in payload:raise ValueError('unavailable RGB')
        alert=g.tick(t,serial,payload.get(serial),batch,tuple(self.prev))
        if variant=='guard' and alert:self.trip('frozen_observations')
        decision=upstream(self,t,visual,clear,beat)
        monitor.append([t,serial,g.views['front'][2],g.views['depth'][0],g.views['depth'][2],
                        alert,bool(decision),self.fault,*map(float,self.prev)])
        return decision
    with patch.object(Room,'frame',color),patch.object(Wide,'frame',wide),patch.object(Safety,'sample',sample),\
          patch.object(Calendar,'add',enqueue),patch.object(Bus,'read',receive),patch.object(Range,'read',range_input if kind=='total' else received):
        e=scene.worker(args,mode=mode,case='ok')
    if not monitor or not n[0]:raise ValueError('missing observations')
    if kind=='total':
        if not ranges:raise ValueError('missing range')
        (args[0]/'range_input.json').write_text(json.dumps(ranges))
    (args[0]/'stream.json').write_text(json.dumps(dict(job=job,captured=captured,monitor=monitor,drops=drops)))
    return e

def run(dest,job):
    from s2r_waitstation import scene
    if job not in CASES:raise ValueError('unexpected case')
    design,mode=scene.plan('ok','K632')
    if design['device'] is not False:raise ValueError('simulation only')
    folder=dest/job/'ok/K632'
    folder.mkdir(parents=True)
    scene.run.invoke(folder/scene.G,1,design,partial(worker,mode=mode,job=job))
    print('done',job,flush=True)

if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
