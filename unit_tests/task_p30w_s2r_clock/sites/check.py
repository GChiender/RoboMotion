"""Offline wheel saturation audit using saved mission command prefixes."""
import csv, hashlib, json, sys, io
from pathlib import Path
from unittest.mock import patch
import numpy as np
import mujoco as mj
from s2r_jointloop import mission

here = Path(__file__).resolve().parent
src = here.parents[1]/'task_p30w_s2r_initial/sites_verify/full'


def replay(room, model, a, bad, t):
    w,p = mission.setup(room,'flat',model)
    d = w.data
    for expected in a['warm']:
        _,hit = p.step(w,np.zeros(3))
        assert not hit and np.array_equal(np.r_[d.qpos[:7],d.qvel[:6]],expected)
    commands, states, mit, names = (a[k] for k in ('command','plant','mit','axis'))
    result = []
    original = mj.mj_step
    def observe(m,d):
        nonlocal j
        k = i-int(model=='fit1' and j<11)
        q,dq,ff,kp,kd,limit = mit[k,-4:].T
        vel = d.qvel[w.vi[-4:]]
        tau = ff+kp*(q-d.qpos[w.qi[-4:]])+kd*(dq-vel)
        cap = np.minimum(limit,w.limit[-4:])
        applied = d.ctrl[w.ai[-4:]]
        assert (cap==60).all() and np.array_equal(applied,np.clip(tau,-cap,cap))
        for z in np.flatnonzero(abs(tau)>cap):
            assert j==(11 if model=='fit1' else 0)
            assert mit[i-1,z+12,4]==3 and kd[z]==12 and dq[z]==0 and ff[z]==kp[z]==0
            assert np.any(commands[i-1]) and not np.any(commands[i])
            name = names[z+12]
            assert name == m.joint(m.dof_jntid[w.vi[z+12]]).name
            row = dict(id=room['id'],label=room['label'],model=model,axis=name,
                       cycle=i,step=j,t_ms=i*20+j*.5,end_ms=i*20+j*.5+.5,
                       request_nm=tau[z],applied_nm=applied[z],target_rad_s=dq[z],
                       actual_rad_s=vel[z],kd=kd[z],x=d.qpos[0],y=d.qpos[1],
                       vx_cmd=commands[i,0],vy_cmd=commands[i,1],yaw_cmd=commands[i,2])
            print(row,flush=True)
            result.append(row)
        j+=1
        return original(m,d)
    for i in range(int(bad[-1])+1):
        j=0
        if i in bad:
            with patch.object(mj,'mj_step',observe):
                u,hit=p.step(w,commands[i])
            assert j==40
        else:
            u,hit=p.step(w,commands[i])
        assert not hit and np.array_equal(u,mit[i]) and np.array_equal(t[i],p.effort[-1])
        assert np.array_equal(states[i],np.r_[d.qpos[:7],d.qvel[:6],d.qpos[w.qi],d.qvel[w.vi]])
    assert len({x['t_ms'] for x in result})==t[:,2].sum()
    return result


def save(name, rows):
    f=io.StringIO()
    out=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
    out.writeheader()
    out.writerows(rows)
    raw=f.getvalue().encode('utf-8-sig')
    path=here/name
    if path.exists():
        assert path.read_bytes()==raw
    else:
        with path.open('xb') as stream:
            stream.write(raw)


def main(base):
    maps=json.loads((src/'地图.json').read_text())
    results={}
    events=[]
    modes=[]
    for r in csv.DictReader((src/'逐圈.csv').read_text(encoding='utf-8-sig').splitlines()):
        sid,model=r['id'],r['model']
        room=dict(maps[sid],id=sid)
        trace=base/r['trace']
        assert hashlib.sha256(trace.read_bytes()).hexdigest()==r['trace_sha']
        assert room['label']==r['label'] and r['passed']=='True'
        with np.load(trace) as a:
            t=a['torques']
            xy=np.vstack([a['warm'][:,:2],a['plant'][:,:2]])
            length=np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()
            assert abs(length-float(r['length_m']))<1.e-8
            assert np.isfinite(t).all() and len(xy)==160+len(t)
            assert np.all(t[:,2]>=0) and (t[:,2]<=40).all()
            bad=np.flatnonzero(t[:,2]>0)
            assert np.array_equal(bad,np.flatnonzero(t[:,0]>60))
            rows=replay(room,model,a,bad,t) if len(bad) else []
            events.extend(rows)
            if rows:
                cmds=a['command']
                for z in rows:
                    before=cmds[z['cycle']-1]
                    modes.append(dict(id=sid,model=model,previous_vx=before[0],previous_vy=before[1],
                                      previous_yaw=before[2],previous_kd=3,current_kd=12,
                                      prefix_sha=hashlib.sha256(xy[:210].tobytes()).hexdigest()))
        row=results.setdefault(sid,dict(id=sid,label=r['label'],family=room['family'],geometry=room['hash']))
        data=dict(length_m=r['length_m'],gap_mm=r['gap_mm'],peak_nm=t[:,0].max(),
                  brake_nm=t[:,1].max(),over_steps=int(t[:,2].sum()),axis=' '.join(x['axis'] for x in rows),
                  cycles=len(t),trace_sha=r['trace_sha'])
        assert model+'_cycles' not in row
        row.update({model+'_'+k:v for k,v in data.items()})
    assert len(results)==len(maps)==60
    for row in results.values():
        for k in ('peak_nm','length_m','gap_mm'):
            row['fit1_minus_sr9_'+k]=float(row['fit1_'+k])-float(row['sr9_'+k])
    save('切换前.csv',modes)
    save('逐轮限幅.csv',events)
    save('跨模型.csv',list(results.values()))


if __name__=='__main__':
    if not __debug__: raise RuntimeError("enable assertions")
    main(Path(sys.argv[1]))
