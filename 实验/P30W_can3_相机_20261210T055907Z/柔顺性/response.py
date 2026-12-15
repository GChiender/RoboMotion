"""Offline scalar projection of a pinned P30W, no robot I/O."""
import json, math
from pathlib import Path
import mujoco as mj
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
def resource(kind):
    return HERE.parent / '主板文件' / 'share' / ('latentos_' + kind) / 'robot/P30W/C0/HW0D3'

def target(t, start, delta, ramp):
    x = min(1., max(0., t / ramp)) if ramp else 1.
    return start + delta * (x**3 * (10 + x * (-15 + 6*x)))

def clip(torque, limit):
    return max(-limit, min(limit, torque))

def simulate(joint='FL_thigh_joint', delta_rad=.04, ramp_s=.2, kp_multiplier=1., kd_multiplier=1.):
    if not (0 <= ramp_s <= .5 and 0 < abs(delta_rad) <= .1 and
            0 < kp_multiplier <= 2 and 0 < kd_multiplier <= 2):
        raise ValueError('Outside the scope of the small-amplitude simulation')
    p = yaml.safe_load((resource('policy')/'locomotion/default/policy.yaml').read_text())
    hardware = yaml.safe_load((resource('config')/'robot/joint_info.yaml').read_text())['config']
    h = [j['name'] for j in hardware].index(joint)
    i = p['joint_names'].index(joint)
    if p['joint_type'][i] != 'position':
        raise ValueError('Select a position-controlled leg joint')
    m = mj.MjModel.from_xml_path(str(resource('assets')/'p30w_c0_hw0d3.xml'))
    d = mj.MjData(m)
    for name, pos in zip(p['joint_names'], p['default_joint_pos'], strict=True):
        d.joint(name).qpos[0] = pos
    j = m.joint(joint)
    u = m.actuator('motor_' + joint)
    assert m.actuator_trnid[u.id,0] == j.id and u.gear[0] == 1
    v = int(j.dofadr[0])
    q = int(j.qposadr[0])
    dt = m.opt.timestep
    q0 = float(d.qpos[q])
    kp, kd = p['joint_kp'][i] * kp_multiplier, p['joint_kd'][i] * kd_multiplier
    limit = float(min(p['max_effort'][i],hardware[h]['physical_limits']['effort'],min(abs(u.ctrlrange))))
    assert limit > 0 and j.range[0] < q0 + delta_rad < j.range[1]
    mass = np.empty((m.nv,m.nv))
    trace = []
    # Other coordinates are fixed. Their ideal reaction forces do no virtual work here.
    for k in range(round(1.5/dt)+1):
        t = k*dt
        ref = target(t,q0,delta_rad,ramp_s)
        mj.mj_forward(m,d)
        assert d.nefc == 0 and d.ncon == 0 and m.dof_frictionloss[v] == 0
        mj.mj_fullM(m,d,mass)
        bias = d.qfrc_bias[v]
        tau = clip(bias + kp*(ref-d.qpos[q]) - kd*d.qvel[v], limit)
        d.ctrl[u.id] = tau
        mj.mj_fwdActuation(m,d)
        accel = (d.qfrc_actuator[v]+d.qfrc_passive[v]-bias)/mass[v,v]
        trace.append([t,ref,d.qpos[q],d.qvel[v],tau,accel,bias])
        d.qvel[v] += dt*accel
        d.qpos[q] += dt*d.qvel[v]
    x = np.asarray(trace)
    assert np.isfinite(x).all()
    # Include the transition from pre-trial static compensation to command at t=0.
    effort_rate = np.diff(x[:,4],prepend=x[0,6])/dt
    err = x[:,1]-x[:,2]
    result = dict(joint=joint, hardware_index=h, policy_index=i, actuator_index=u.id,
                  kp=kp,kd=kd,dt_s=dt,delta_rad=delta_rad,ramp_s=ramp_s,limit_Nm=limit,
                  inertia_kg_m2=mass[v,v],initial_hold_Nm=x[0,6],
                  peak_abs_effort_Nm=max(abs(x[:,4])),
                  peak_abs_effort_rate_Nm_s=max(abs(effort_rate)),
                  peak_abs_acceleration_rad_s2=max(abs(x[:,5])),
                  peak_abs_speed_rad_s=max(abs(x[:,3])),
                  max_reference_error_rad=max(abs(err)),
                  final_abs_error_rad=abs(err[-1]),
                  rms_reference_error_rad=math.sqrt(np.mean(err**2)),
                  abs_final_goal_error_at_200ms_rad=abs(q0+delta_rad-x[round(.2/dt),2]),
                  saturation_samples=int(sum(abs(x[:,4])>=limit)))
    return result,x

if __name__ == '__main__':
    cfg = json.loads((HERE/'参数.json').read_text())
    ramps = cfg.pop('ramp_s')
    out = []
    for index,ramp in enumerate(ramps):
        meta,x = simulate(**cfg,ramp_s=ramp)
        out.append(meta)
        np.savetxt(HERE/f'trace_{index}.tsv', x, delimiter='\t',fmt='%.12g',
                   header='t_s\treference_rad\tq_rad\tdq_rad_s\ttau_Nm\tddq_rad_s2\tbias_Nm',comments='')
    report = json.dumps({'mujoco':mj.__version__,'runs':out}, indent=2, allow_nan=False)
    (HERE/'结果.json').write_text(report+'\n')
    print(report)
