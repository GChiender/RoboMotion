"""Compare dual real-image feedback on a simulated P30W. No use of true orientation in controller."""
from pathlib import Path
import sys,json,math
import numpy as np
from . import Observer,drive_filter,DT,sync_views
from .native import world,record,Modes
from .loop import GOALS
from .identify import write
from s2r_vision.pixels import PixelReplayCamera

def evaluate(robot,cams,goal,initial,theta,cfg,mask=False):
    robot.reset()
    for _ in range(80):robot.step([0.,0.,0.])
    def heading():
        w,x,y,z=robot.data.qpos[3:7]
        return math.atan2(2*(z*w+x*y),w*w+x*x-y*y-z*z)
    base=robot.data.qpos[:2].copy()
    step=Observer();history=[];trajectory=[];log=[];actual=[]
    pending=[{},{}]
    angle=0.;delta=0.;last=heading();memory=0.
    for i in range(50):
        omega=float(robot.data.qvel[5])
        # Only the replay environment selects a camera frame from simulated pose.
        frames=[c.observe(initial+math.degrees(angle),initial+goal,direction=0 if abs(omega)<.05 else np.sign(omega)) for c in cams]
        if mask and 8<=i<15:frames[0]=dict(valid=False,reason='masked')
        estimate=step.update(*pending,delta)
        cmd=step.control(omega,memory,theta)
        if estimate is None and cmd!=0:raise ValueError('unobserved command')
        memory=.5*memory+.5*cmd
        history.extend([cmd]*5)
        delta=0.
        for filtered in drive_filter(history,cfg['scale'],cfg['smoothing_half_s'])[-5:]:
            before=float(robot.data.qvel[5])
            robot.step([0.,0.,filtered])
            delta+=math.degrees((before+float(robot.data.qvel[5]))*.5*DT)
            h=heading();angle+=math.remainder(h-last,2*math.pi);last=h
            actual.append(goal-math.degrees(angle))
            trajectory.append(record(robot))
        log.append(dict(time=(i+1)*.1,confident=estimate is not None,observations=pending,estimated_error_before_deg=estimate,
                        cmd=cmd,true_error_after_deg=actual[-1],hold=step.hold))
        pending=frames
    v=np.array(trajectory)
    tilt=np.degrees(np.arccos(np.clip(1-2*np.sum(v[:,4:6]**2,axis=1),-1,1)))
    stable=bool(tilt.max()<45 and v[:,2].min()>.25)
    peak=max(abs(x) for x in actual[-25:])
    rate=float(abs(v[-25:,9]).max())
    stats=dict(goal_deg=goal,initial_deg=initial,final_error_deg=actual[-1],max_error_last_half_deg=peak,
               max_rate_last_half=rate,passed=stable and peak<=5 and rate<=.05 and all(x['confident'] for x in log[-5:]),
               stable=stable,max_tilt_deg=float(tilt.max()),max_drift_m=float(np.linalg.norm(v[:,:2]-base,axis=1).max()),
               invalid=sum(not x['confident'] for x in log[1:]))
    return stats,log,v

def synchronize(a,b):
    """Bind the simulator's two view indices to the same recorded instant."""
    audit=[]
    for sign in [1,-1]:
        pairs=sync_views(a._sweeps[sign],b._sweeps[sign])
        if not pairs:
            raise ValueError('no synchronized images')
        for column,camera in enumerate((a,b),start=1):
            camera._sweeps[sign]=[(p[0],p[column]) for p in pairs]
            camera._angles[sign]=[p[0] for p in pairs]
        for _,left,right in pairs:
            audit.append(dict(sign=sign,video2=left['sequence'],video0=right['sequence'],
                              dt_ns=left['observed_board_ns']-right['observed_board_ns']))
    return audit

def run(root,session,paired=False):
    out=root/'双摄惯导闭环'
    if paired:out=out/'同步复核'
    out.mkdir()
    config=json.loads((root/'原厂策略闭环/selected.json').read_text())
    policy=json.loads((root/'运动策略/policy.json').read_text())
    w=world()
    stats={}
    with PixelReplayCamera(root/'视觉',session,'video2') as a,PixelReplayCamera(root/'视觉',session,'video0') as b:
        if paired:write(out/'pairs.json',synchronize(a,b))
        sets=[('repeat',[(g,0) for g in GOALS]),
                          ('different',[(g,offset) for g,offset in zip([45,-45,75,-75,105,-105,135,-135],[28,-31,-62,64,110,-113,-97,99])]),
                          ('loss',[(90,0)])]
        if paired:
            sets.append(('additional',list(zip([40,-40,100,-100,140,-140],[158,-163,105,-88,53,-49]))))
        for key,goals in sets:
            logs=[]
            for goal,offset in goals:
                if paired:a.last_direction=b.last_direction=1
                report,trace,v=evaluate(w,[a,b],goal,offset,policy['params'],config,mask=key=='loss')
                if paired:
                    for item in trace:
                        x,y=item['observations']
                        if x.get('valid') and y.get('valid'):
                            assert abs(x['observed_board_ns']-y['observed_board_ns'])<=10_000_000
                logs.append(report)
                stem=key+f'_{goal:+d}'
                if key=='loss':assert all(x['cmd']==0 for x in trace[9:16])
                write(out/(stem+'.json'),dict(summary=report,trace=trace))
                np.savez_compressed(out/(stem+'.npz'),trajectory=v,joints=w.actor.driver.walk.names)
            error=np.abs([r['final_error_deg'] for r in logs])
            stats[key]=dict(n=len(logs),passed=sum(r['passed'] for r in logs),stable=sum(r['stable'] for r in logs),
                            mae=float(error.mean()),max_error=float(error.max()),rows=logs)
            print(key,{k:v for k,v in stats[key].items() if k!='rows'},flush=True)
    write(out/'metrics.json',stats)

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),'paired' in sys.argv[3:])
