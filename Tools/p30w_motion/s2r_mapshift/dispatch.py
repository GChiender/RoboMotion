"""Shared simulated timeline. No hardware path or external model provider."""
from math import dist
import numpy as np
from hashlib import sha256
from s2r_obstruction.route import Job,near,RADIUS,EPS,replacement
from s2r_obstruction.world import gc
from s2r_obstruction.optic import render,read_rgb
from s2r_obstruction.source import policy
from .world import Environment
from .epoch import EpochGate
from .epoch_current import decide_current as review
from .source import require,put

class Halt(Exception):pass
def run(folder,site,mode,entry):
    meta,scene,cfg=entry
    folder.mkdir()
    plan=cfg['normal']['result']
    extra=cfg['blocked' if mode=='reopen' else 'detour']['extra'] if mode in ('late','reopen','blink') else []
    rig=Environment(site,scene,extra,mode)
    events=[];orders=[];receipts=[];boards=[];views=[];stations=[];seen=[]
    starting=plan['legs'][0]
    gate=EpochGate()
    job=None
    def tick(**opts):return job.tick(rig.ms,rig.monitor.stop,**opts)
    def expect(want,**opts):
        got=tick(**opts)
        if got!=want:
            if got=='REVIEW':raise Halt('review')
            raise ValueError((want,got,events[-1]))
    def cancel():
        expect('HOLD',block=True)
        rig.idle()
        expect('CANCELLED',block=True,cancel=True)
    def move(item,k):
        start=rig.ms
        inspect=item['step']['skill']=='inspect'
        hold=quiet=0
        while rig.ms-start<29800:
            t=rig.ms
            if rig.fault and not rig.stop:
                rig.stop.update(request=t,reason=rig.fault,action=job.active)
            stopping=bool(rig.stop and 'resume' not in rig.stop)
            if stopping:
                if rig.monitor.stop and 'stopped' not in rig.stop:rig.stop['stopped']=t
                if t%200==0:
                    quiet_ok=not rig.fault and rig.monitor.stop and t>rig.stop['request']
                    status=tick(block=not quiet_ok or 'hold' not in rig.stop,observed=quiet_ok and 'hold' in rig.stop)
                    if status=='HOLD':
                        rig.stop.setdefault('hold',t)
                        if t-rig.stop['request']>=4400:
                            require(rig.monitor.stop,'not settled')
                            rig.idle()
                            expect('CANCELLED',block=True,cancel=True)
                            raise Halt('no_anchor')
                    elif status=='RUNNING':
                        require(quiet_ok and 'hold' in rig.stop,'invalid resume')
                        rig.stop['resume']=t
                        stopping=False
                    else:raise ValueError(status)
                if stopping:
                    rig.step()
                    if not any(rig.cmd):rig.stop.setdefault('zero',rig.ms)
                    continue
            elif t>start and t%200==0:
                if hold>=1500 and rig.monitor.stop:
                    if inspect or quiet>=3:return rig.measure(item)
                    quiet+=1
                else:quiet=0
                expect('RUNNING')
            pose=rig.pose
            goal,h=item['end'],item['yaw']
            permit=not hold and not inspect
            raw=gc.approach(pose,goal,h,permit)
            cmd=rig.terminal.tick(*pose[:2],gc.heading(pose),goal,h,raw,permit)
            if any(cmd):cmd=gc.variant.adjust('center',pose,goal,h,item['start'],cmd)
            else:hold+=20
            rig.step(cmd,k)
        expect('RUNNING')
        rig.idle()
        expect('REVIEW')
        raise Halt('timeout')

    def sign(first):
        captures=[]
        start=rig.ms
        old=rig.version
        for i in range(3):
            ms=rig.ms
            version=rig.version
            pose=rig.states[-1][[0,1,-1]].tolist()
            image=render(rig.geometry,starting,pose,'closed' if version==1 else 'open')
            views.append(image)
            rig.idle(100)
            if i==1 and first:expect('RUNNING')
            value=read_rgb(image)['reading']
            rec=gate.frame(rig.ms,ms,version,value,still=bool(rig.monitor.stop))
            captures.append(dict(ms=ms,reading=value,version=version,hash=sha256(image.tobytes()).hexdigest(),count=rec['count']))
        rig.idle(100)
        return dict(start=start,version=old,captures=captures)

    def evaluate(row):
        rig.idle()
        t=rig.ms
        blocked=near(rig.geometry,plan['legs'][1])<RADIUS-EPS
        stamp=t if mode!='stale' else rig.zero+300
        result=review(gate,t,stamp,rig.version,bool(blocked),still=bool(rig.monitor.stop))
        reads=[z['reading'] for z in row['captures']]
        prior=policy(reads[-1] if len(set(reads))==1 else 'unknown',row['version']==1)
        boards.append(dict(row,ms=t,blocked=bool(blocked),stamp=stamp,current=rig.version,
                           legacy=prior,decision=result['decision'],reason=result['reason']))
        return result['decision']

    def mission():
        nonlocal job,plan
        for phase in range(2):
            orders.append(plan)
            job=Job(f'check-{site}-{mode}-{phase}',plan,events)
            try:
                if phase:
                    expect('HOLD',block=True)
                    for j in range(11):
                        rig.idle()
                        ok=rig.version==boards[-1]['current'] and rig.monitor.stop and not rig.fault and all(
                            near(rig.geometry,leg)>=RADIUS-EPS for leg in plan['legs'])
                        require(ok,'clearance')
                        expect('QUEUED' if j==10 else 'HOLD',observed=True)
                else:expect('QUEUED')
                again=False
                for i,item in enumerate(job.route):
                    if rig.ms==events[-1]['ms']:rig.idle()
                    require(not rig.fault,'unauthorized')
                    expect('ACCEPTED')
                    begin=rig.ms
                    error=move(item,len(receipts))
                    inspect=item['step']['skill']=='inspect'
                    first=inspect and not stations
                    if first and gc.arrived(*error):
                        rig.zero=rig.ms
                        expect('RUNNING')
                        row=sign(True)
                        error=rig.measure(item)
                    valid=gc.arrived(*error)
                    receipts.append(dict(**item,action=job.active,begin=begin,end_ms=rig.ms,error=error,success=valid))
                    if not valid:
                        cancel()
                        return 'off_target'
                    if inspect:
                        n=item['station']
                        panel=gc.panel('alarm' if (int(site[1:])+n)%4==0 else 'normal',1000+int(site[1:])*7+n)
                        word=gc.classify(panel)
                        panel.save(folder/f'station{n}.png')
                        if word=='unknown':
                            cancel()
                            return 'unreadable'
                        require(n not in stations,'duplicate')
                        stations.append(n)
                        seen.append(dict(station=n,ms=rig.ms,result=word))
                    expect('COMPLETED' if i==len(job.route)-1 else 'STEP_DONE',report=error[:2])
                    if first:
                        result=evaluate(row)
                        if result=='go':rig.ready=True;continue
                        cancel()
                        for j in range(4):
                            rig.idle()
                            result=evaluate(sign(False))
                            if result=='go' or (result=='replan' and j==3):break
                        if result=='hold':return 'stale'
                        plan=replacement(rig.geometry,n,plan['order'][1:])
                        if not plan:return 'isolated'
                        rig.ready=True
                        again=True
                        break
                if not again:return 'complete' if len(stations)==3 else 'returned'
            finally:job.close()
        raise RuntimeError('more than two plans')
    try:outcome=mission()
    except Halt as e:outcome=str(e)
    rig.idle(1000)
    rig.save(folder)
    if views:np.savez_compressed(folder/'sign.npz',rgb=views)
    record=dict(site=site,mode=mode,offline=True,hardware=False,events=events,plans=orders,receipts=receipts,
      stations=stations,visits=seen,boards=boards,changes=rig.timeline,trigger=rig.origin,stop=rig.stop,
      ms=rig.ms,outcome=outcome,settled=bool(rig.monitor.stop))
    put(folder/'log.json',record)
    return site,mode,outcome,rig.ms
