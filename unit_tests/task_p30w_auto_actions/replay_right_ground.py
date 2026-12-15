"""Calibrate wheel/ground sliding friction on right turn 001; freeze and test on 002."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools/p30w_motion"))
import dynamics

# Chosen before comparing either right-turn trajectory. Use factory friction as the tie-breaker.
MU = (0.7, 0.5, 0.9)
MS = 1_000_000


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def euler(q):
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    x, y, z, w = q.T
    fx, fy = w*w+x*x-y*y-z*z, 2*(w*z+x*y)
    return (np.degrees(np.unwrap(np.arctan2(fy, fx))),
            np.degrees(np.arccos(np.clip(1-2*(x*x+y*y), -1, 1))), np.hypot(fx, fy))


class Action:
    def __init__(self, directory):
        self.directory = directory
        self.source = read(directory/"source.json")
        assert not self.source["gaps"], "A gap splits a physical simulation episode."
        mark = self.source["markers"]
        self.ref = mark["reference_board_ns"]
        with np.load(directory/"factory.npz", allow_pickle=False) as raw:
            self.factory = {k:raw[k] for k in ("t_ns","base_xyz","quat_xyzw","gyro")}
        with np.load(directory/"native.npz", allow_pickle=False) as raw:
            window = dict(raw)
        window["t0_ns"], window["t1_ns"] = self.factory["t_ns"][[0,-1]]
        self.inputs = dynamics.inputs(window, history_ns=40*MS)[:5]
        self.robot = dynamics.load_model(self.source["urdf"])
        assert self.robot.sources["urdf_sha256"] == self.source["urdf_sha256"]
        sim_t0, sim_t1 = self.inputs[:2]
        board = window["raw_imu_send_ns"]
        host = window["raw_imu_mono_ns"]
        mask = (board >= self.ref) & (board >= sim_t0) & (board <= sim_t1) & (host <= mark["tail_host_ns"])
        self.board = board[mask]
        assert self.board[0] == self.ref and np.all(np.diff(self.board) > 0)
        assert 0 <= mark["tail_host_ns"] - host[mask][-1] < 10*MS
        self.t = (self.board-self.ref)*1e-9
        self.elapsed_before_reference_s = (self.ref-sim_t0)*1e-9
        self.tail = self.board >= self.board[-1]-500*MS
        self.move = host[mask] <= mark["sdk_zero_host_ns"]
        imu = window["raw_imu"][mask]
        yaw,self.real_tilt,projection = euler(imu[:,6:10])
        assert abs(np.degrees(np.angle(np.exp(1j*(np.radians(yaw[0])-mark["reference_yaw_rad"]))))) < .0001
        assert projection.min() >= .1
        self.yaw = yaw-yaw[0]
        self.gyro = imu[:,5]

    def run(self, mu):
        if mu == MU[0]:
            return self.factory
        robot = copy.copy(self.robot)
        robot.model = copy.copy(self.robot.model)
        m = robot.model
        assert m.npair == 0
        floor = m.geom("floor").id
        for leg in ("FL","FR","RL","RR"):
            wheel = m.geom(f"{leg}_foot_0").id
            assert m.geom_priority[wheel] == m.geom_priority[floor] and m.geom_condim[floor] == 3
            assert m.geom_friction[floor,0] == .5 and m.geom_friction[wheel,0] == MU[0]
            m.geom_friction[wheel,0] = mu
        return dynamics.simulate(robot,*self.inputs)

    def evaluate(self, sim):
        stamp = (sim["t_ns"]-self.ref)*1e-9
        assert stamp[0] <= 0 and self.t[-1] <= stamp[-1]
        syaw,stilt,projection = euler(sim["quat_xyzw"])
        sample = lambda a: np.interp(self.t, stamp, a)
        yaw = sample(syaw)-np.interp(0.,stamp,syaw)
        gyro = sample(sim["gyro"][:,2])
        height = sim["base_xyz"][:,2]
        residual = yaw-self.yaw
        rmse = lambda e: float(np.sqrt(np.mean(e*e)))
        terminal = float(np.median(yaw[self.tail]))
        observed = float(np.median(self.yaw[self.tail]))
        low = float(height.min())
        tilt_deg = float(stilt.max())
        excursions = np.flatnonzero(stilt > 5)
        # The two conditions catch simulated rollover/collapse, and independently
        # track when yaw becomes undefined for a nearly vertical body forward axis.
        metrics = dict(yaw_rmse_deg=rmse(residual), driving_yaw_rmse_deg=rmse(residual[self.move]),
                       yaw_terminal_tail_median_deg=terminal, real_terminal_tail_median_deg=observed,
                       terminal_sim_minus_real_deg=terminal-observed, max_abs_yaw_error_deg=float(abs(residual).max()),
                       gyro_z_rmse_rad_s=rmse(gyro-self.gyro), max_sim_tilt_deg=tilt_deg,
                       max_real_tilt_deg=float(self.real_tilt.max()), base_height_initial_m=float(height[0]),
                       simulation_warmup_to_reference_s=self.elapsed_before_reference_s,
                       sim_tilt_at_reference_deg=float(np.interp(0.,stamp,stilt)),
                       real_tilt_at_reference_deg=float(self.real_tilt[0]),
                       first_sim_tilt_above_5_deg_rel_reference_s=(float(stamp[excursions[0]]) if len(excursions) else None),
                       base_height_min_m=low, base_height_final_m=float(height[-1]),
                       min_forward_xy_projection=float(projection.min()),
                       upright_and_yaw_observable=bool(tilt_deg<45 and low > .55*height[0] and projection.min() >= .1))
        return metrics, dict(yaw_deg=yaw,gyro_z_rad_s=gyro,tilt_deg=sample(stilt),base_height_m=sample(height))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("joint_replay_dir",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    report = dict(candidate_wheel_slide_mu=list(MU),
                  selection="001 only, lowest whole-action yaw RMSE among candidates with tilt <45°, "
                  "height >55% of initial and horizontal forward projection >=0.1 for the complete simulation. "
                  "With no admissible candidate, retain factory and mark contact calibration unvalidated.",
                  model="Same native 16-axis MIT packets; same floating base, initial measured joint/IMU state, "
                  "0.5ms maximum integration step and factory actuator parameters. Only sliding friction of the four wheel "
                  "collision geometries changes. Floor=0.5, equal geom priorities, no explicit pairs. "
                  "Body height is simulated; robot has no measured base-position stream in this comparison.",
                  metric="Signed horizontal relative yaw (left positive), independent unwrap on native board time, "
                  "each series zeroed at the identical recorded controller reference. Errors compare native IMU "
                  "samples from that reference to trial.end+5s. Terminal statistic is the median of the last "
                  "0.5s; body-frame gyro-z is compared directly in rad/s. No per-trial time shift, output gain or correction.",
                  implementation_sha256=digest(Path(__file__)),trials={})
    for name in ("001","002"):
        action = Action(args.joint_replay_dir/name)
        chosen = report.get("locked_mu")
        candidates = MU if name=="001" else tuple(dict.fromkeys((MU[0],chosen)))
        metrics,curves = {},{}
        for mu in candidates:
            metrics[mu],curves[mu] = action.evaluate(action.run(mu))
        if name=="001":
            eligible = [mu for mu in MU if metrics[mu]["upright_and_yaw_observable"]]
            chosen = min(eligible,key=lambda mu:metrics[mu]["yaw_rmse_deg"]) if eligible else MU[0]
            report.update(locked_mu=chosen,train_has_upright_candidate=bool(eligible))
        out = args.output/name
        out.mkdir(exist_ok=True)
        series = dict(board_ns=action.board,time_from_reference_s=action.t,real_yaw_deg=action.yaw,
                      real_gyro_z_rad_s=action.gyro,real_tilt_deg=action.real_tilt)
        for prefix,mu in (("baseline",MU[0]),("calibrated",chosen)):
            series.update({prefix+"_"+k:v for k,v in curves[mu].items()})
        np.savez_compressed(out/"imu_curves.npz",**series)
        report["trials"][name]=dict(run_uuid=action.source["run_uuid"],board_reference_ns=action.ref,
                native_imu_count=len(action.t),tail_samples=int(action.tail.sum()),
                last_board_ns=int(action.board[-1]),first_zero_time_s=float(action.t[action.move][-1]),
                comparison_seconds=float(action.t[-1]),checks_by_mu=metrics,
                baseline=metrics[MU[0]],frozen=metrics[chosen],
                inputs_sha256={k:digest(action.directory/k) for k in ("source.json","native.npz","factory.npz")},
                curves_sha256=digest(out/"imu_curves.npz"))
    (args.output/"body_ground.json").write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2)+"\n")


if __name__=="__main__":
    main()
