"""Run a local free-body test with frozen models and optional real-pixel observations."""
from pathlib import Path
import sys,contextlib,math,json
import numpy as np
from . import drive_filter,settled20,vision_step
from .native import world,record
from .identify import write
from s2r_vision.pixels import PixelReplayCamera
GOALS=[30,-30,60,-60,90,-90,120,-120,150,-150]

def simulate(robot,camera,goal,theta,scale,half,drop=False):
    robot.reset()
    if camera is not None:camera.last_direction=1
    for _ in range(80):robot.step([0.,0.,0.])
    def heading():
        q=robot.data.qpos[3:7]
        return math.atan2(2*(q[0]*q[3]+q[1]*q[2]),q[0]**2+q[1]**2-q[2]**2-q[3]**2)
    last=heading();angle=0.;mem=0.
    startxy=robot.data.qpos[:2].copy()
    pending=dict(valid=False,reason='initial_latency')
    trace=[];commands=[];samples=[];errors=[]
    for i in range(50):
        gz=float(robot.data.qvel[5])
        if camera is None:
            current=dict(valid=True,confidence=1.,error_deg=goal-math.degrees(angle),reason='simulation_state')
        elif drop and 8<=i<15:
            current=dict(valid=False,reason='masked')
        else:
            current=camera.observe(math.degrees(angle),goal,direction=0 if abs(gz)<.05 else np.sign(gz))
        obs,pending=pending,current
        u=vision_step(obs,gz,mem,theta,age_s=.1)
        if not obs['valid'] and u!=0:raise AssertionError('command on missing frame')
        mem=.5*mem+.5*u
        commands.extend([u]*5)
        for smoothed in drive_filter(commands,scale,half)[-5:]:
            robot.step([0.,0.,smoothed])
            y=heading();angle+=math.remainder(y-last,2*math.pi);last=y
            errors.append(math.radians(goal)-angle)
            samples.append(record(robot))
        trace.append(dict(index=i,sim_s=(i+1)*.1,observation=obs,command=u,
                post_yaw_deg=math.degrees(angle),post_omega=float(robot.data.qvel[5]),
                post_error_deg=goal-math.degrees(angle)))
    v=np.asarray(samples)
    tilt=np.degrees(np.arccos(np.clip(1-2*np.sum(v[:,4:6]**2,axis=1),-1,1)))
    t=np.degrees(errors)
    rate=v[:,9]
    good=settled20(errors,rate)
    stable=bool(tilt.max()<45 and v[:,2].min()>.25)
    r=dict(goal_deg=goal,final_error_deg=float(t[-1]),max_error_last_half_deg=float(abs(t[-25:]).max()),
        max_rate_last_half=float(abs(rate[-25:]).max()),passed=good and stable,stable=stable,
        max_tilt_deg=float(tilt.max()),max_drift_m=float(np.linalg.norm(v[:,:2]-startxy,axis=1).max()),
        invalid_frames=sum(not row['observation']['valid'] for row in trace[1:]))
    return r,trace,v

def execute(out,session):
    directory=out/'视觉运动闭环'/'统一复核';directory.mkdir(parents=True)
    card=json.loads((out/'运动策略/policy.json').read_text())
    cfg=json.loads((out/'原厂策略闭环/selected.json').read_text())
    robot=world()
    result={}
    for channel in ['state','video2','video0']:
        resource=PixelReplayCamera(out/'视觉',session,camera=channel) if channel!='state' else contextlib.nullcontext()
        with resource as cam:
            for name in ['baseline','params']:
                label=channel+'_'+name
                rows=[]
                for g in GOALS:
                    case=label+f'_{g:+d}'
                    report,trace,v=simulate(robot,cam,g,card[name],cfg['scale'],cfg['smoothing_half_s'])
                    rows.append(report)
                    write(directory/(case+'.json'),dict(summary=report,trace=trace))
                    np.savez_compressed(directory/(case+'.npz'),trajectory=v,joints=robot.actor.driver.walk.names)
                err=np.abs([r['final_error_deg'] for r in rows])
                result[label]=dict(count=len(rows),passed=sum(r['passed'] for r in rows),
                        stable=sum(r['stable'] for r in rows),mae_deg=float(err.mean()),max_error_deg=float(err.max()),
                        invalid=sum(r['invalid_frames'] for r in rows),cases=rows)
                print(label,{k:v for k,v in result[label].items() if k!='cases'},flush=True)
            if cam is not None:
                report,trace,v=simulate(robot,cam,90,card['params'],cfg['scale'],cfg['smoothing_half_s'],drop=True)
                missing=[r for r in trace if r['observation'].get('reason')=='masked']
                assert len(missing)==7 and not any(r['command'] for r in missing)
                write(directory/(channel+'_missing.json'),dict(summary=report,trace=trace,masked=7))
    write(directory/'metrics.json',result)
if __name__=='__main__':execute(*map(Path,sys.argv[1:]))
