"""Offline diagnostics for native P30W rise, hold, sit and damping transitions."""
import numpy as np

from study import LEG, rmse


def boundaries(stamps, target, anchor):
    """Use the first Kp plateau only. An incomplete cycle must not borrow a later sit."""
    i = int(stamps.searchsorted(anchor))
    kp, pos = target[:, LEG, 3], target[:, LEG, 0]
    if not (0 < i < len(kp) and stamps[i] == anchor and (kp[i-1] == 0).all()):
        raise ValueError("missing rise edge")
    end = np.flatnonzero((kp[i:] != 500.).any(axis=1))
    if not len(end):
        raise ValueError("missing release")
    z = i + int(end[0])
    if z == i or not (kp[z] == 0).all():
        raise ValueError("partial stiffness transition")
    if not np.allclose(pos[z-1], np.tile([0.,3.1,-2.5], 4), atol=1e-10, rtol=0):
        raise ValueError("missing seated target before release")
    standing = np.isclose(pos[i:z], np.tile([0.,.8,-1.5], 4), atol=1e-10, rtol=0).all(axis=1)
    hits = np.flatnonzero(standing)
    if not len(hits) or hits[0] == 0 or np.any(np.diff(hits) != 1):
        raise ValueError("missing or ambiguous standing plateau")
    return stamps[[i, i+hits[0], i+hits[-1]+1, z]].tolist()


def gravity(q):
    """World up in the IMU frame, insensitive to yaw and quaternion sign."""
    x, y, z, w = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    return np.column_stack([2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)])


def phase_metrics(v, start, stop):
    """Score each native sample once, preserving the global yaw and simulation state."""
    i = (v['imu_ns'] >= start) & (v['imu_ns'] < stop)
    j = (v['state_ns'] >= start) & (v['state_ns'] < stop)
    if not i.any() or not j.any():
        raise ValueError("empty phase")
    def diff(key, mask=i):
        return v['sim_'+key][mask] - v['real_'+key][mask]
    tilt = diff('tilt')
    return dict(start_ns=int(start), stop_ns=int(stop), n_imu=int(i.sum()), n_state=int(j.sum()),
                leg_rad=rmse(diff('q',j),axis=0).tolist(),
                wheel_rad_s=rmse(diff('wheel',j),axis=0).tolist(),
                gyro_rad_s=rmse(diff('gyro'),axis=0).tolist(),
                tilt_rmse_deg=float(rmse(tilt)), tilt_peak_error_deg=float(abs(tilt).max()),
                tilt_peak_error_ns=int(v['imu_ns'][i][abs(tilt).argmax()]),
                gravity_rmse_deg=float(rmse(v['gravity_error_deg'][i])),
                pitch_rmse_deg=float(rmse(diff('pitch'))), roll_rmse_deg=float(rmse(diff('roll'))),
                yaw_rmse_deg=float(rmse(diff('yaw'))))


def paired(real, sim):
    """First confirmed sample difference and conservative bracket, in milliseconds."""
    if (real['status'] != 'estimated' or sim['status'] != 'estimated'
            or real['channel'] != sim['channel']):
        return None
    effort = "command_effort_change_nm_at_baseline"
    if not real.get(effort,0.) * sim.get(effort,0.) > 0:
        return None
    r0, r1 = real['interval_ms']
    s0, s1 = sim['interval_ms']
    d = real['delay_ms'] - sim['delay_ms']
    bracket = [r0-s1, r1-s0]
    return dict(real_minus_sim_ms=d, bracket_ms=bracket, sample_within_4ms=abs(d) <= 4,
                interval_within_4ms=max(map(abs,bracket)) <= 4)


def constrain_edge(row, start, stop):
    out = dict(row)
    if row['command_ns'] != start:
        out.update(command_ns=None, real=dict(status='no_eligible_edge_at_boundary'),
                   sim=dict(status='no_eligible_edge_at_boundary'))
    for label in ('real','sim'):
        r = out[label]
        if r['status'] == 'estimated' and r['confirmation_ns'] >= stop:
            out[label] = dict(status='phase_boundary')
    out['pair'] = paired(out['real'],out['sim'])
    return out


def damping_only(stamps, target, start, stop):
    x = target[(stamps >= start) & (stamps <= stop)]
    if not len(x) or np.any(x[:,:,1:4] != 0):
        raise ValueError('new drive command during damping window')
