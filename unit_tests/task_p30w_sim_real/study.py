"""Evaluate three fixed P30W plants with the exact native MIT sequence. Offline only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]/"Tools/p30w_motion"), str(HERE.parent/"task_p30w_auto_actions")]
import dynamics as dyn
import joint_response as response
from dynamics_score import rmse, score, quaternion_at
from replay_right_ground import euler
from admission import check_imu, turn_issues, check_partition, check_heart
from support import inferred_pitch, support_config, support_model

NS = 1_000_000_000
MS = NS // 1000
LEG = np.array([not n.endswith("_foot_joint") for n in dyn.JOINTS])
PROFILES = ("factory", "dry", "tight")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+"\n")


def model(robot, profile):
    if profile == "factory":
        return robot
    if profile not in PROFILES:
        raise ValueError(profile)
    src = Path(robot.sources["urdf"])
    xml = dyn.model_xml(ET.parse(src).getroot(), src.with_suffix(".xml"), src.with_name("scene.xml"))
    root = ET.fromstring(xml)
    for name in dyn.JOINTS:
        joint = root.find(f".//worldbody//joint[@name='{name}']")
        joint.set("frictionloss", "1" if name.endswith("_foot_joint") else "6")
        if profile == "tight":
            joint.set("solimpfriction", "0.999 0.999 0.001 0.5 2")
            joint.set("solreffriction", "0.002 1")
    spec = ET.tostring(root, encoding="unicode")
    m = dyn.mj.MjModel.from_xml_string(spec)
    dyn.check_physics(m, dyn.load_urdf(src))
    sources = dict(robot.sources, generated_mjcf_sha256=hashlib.sha256(spec.encode()).hexdigest())
    return replace(robot, model=m, sources=sources)


def audit(w, start, end):
    checks = {}
    faults = []
    for key, pref in (("imu", "raw_imu_"), ("state", ""), ("target", "raw_target_")):
        t, h = (w[pref+f] for f in ("send_ns", "mono_ns"))
        mask = (t >= start) & (t <= end)
        if mask.sum() < 2:
            raise ValueError("short input")
        delta = np.diff(t[mask])
        host = np.diff(h[mask])
        checks[key] = dict(n=int(mask.sum()), max_board_ms=float(delta.max()/MS),
                           max_host_ms=float(host.max()/MS), hz=float((len(delta)*NS)/delta.sum()))
        for k in np.flatnonzero((delta > dyn.MAX_GAP_NS[key]) | (host > 20*MS)):
            faults.append(dict(stream=key, t_s=float((t[mask][k]-start)/NS),
                               board_ms=float(delta[k]/MS), host_ms=float(host[k]/MS)))
        if key == "state":
            bad = (w["state_num"][mask]!=4096) | (w["err_num"][mask]!=0)
            for j in np.flatnonzero(bad.any(axis=0)):
                failed = bad[:,j]
                faults.append(dict(stream=key, axis=str(w["joint_names"][j]), n=int(failed.sum()),
                    at_s=float((t[mask][failed][0]-start)/NS),
                    status=np.unique(w["state_num"][mask][failed,j]).tolist(),
                    err=np.unique(w["err_num"][mask][failed,j]).tolist()))
            checks[key]["wheel_q_range_rad"] = np.ptp(w["q"][mask][:,~LEG], axis=0).tolist()
    return dict(streams=checks, issues=faults)


def init_time(w, meta, anchor):
    times = w["send_ns"]
    if meta["kind"] == "stand":
        candidates = np.argsort(abs(times-(anchor-40*MS)))
        candidates = [i for i in candidates if anchor-100*MS <= times[i] < anchor]
    else:
        k = int(np.searchsorted(w["mono_ns"], meta["trial"]["start_ns"]))
        candidates = range(k, min(k+8, len(times)))
    for i in candidates:
        t = times[i]
        for key in ("raw_target_", "raw_imu_"):
            j = w[key+"send_ns"].searchsorted(t, side="right")-1
            if j < 0 or w[key+"order"][j] >= w["state_order"][i]:
                break
        else:
            return int(t)
    raise ValueError("missing causal initial state")


def edges(t, targets, anchor):
    changes = []
    active = np.abs(np.diff(targets[:,:,:6], axis=0)) > 1e-9
    for j, joint in enumerate(dyn.JOINTS):
        last = int(t[0])
        for k in np.flatnonzero(active[:,j].any(axis=1))+1:
            if t[k] >= anchor and t[k]-last >= response.BASELINE_NS:
                if not LEG[j]:
                    # q is saturated on these wheels. A change of damping with
                    # zero speed demand cannot identify the onset of drive.
                    _, vel, ff, kp, kd, _ = targets[k,j,:6]
                    if kp or abs(ff + kd * vel) <= 1e-9:
                        last = int(t[k])
                        continue
                col = np.flatnonzero(active[k-1,j])[0]
                changes.append(dict(joint=joint, send_ns=int(t[k]), field=dyn.TARGET_FIELDS[col]))
                break
            last = int(t[k])
    return changes


def timing(w, inputs, sim, anchor):
    start, end, _, t, _, _, _, offset = inputs
    state = (w["send_ns"] >= start) & (w["send_ns"] <= end)
    clip = {k:w[k][state] for k in ("send_ns","mono_ns","q","dq","state_num","err_num")}
    clip.update(joint_names=w["joint_names"],target_fields=w["target_fields"])
    for k in ("raw_target","raw_target_send_ns","raw_target_mono_ns"):
        clip[k] = w[k][offset:offset+len(t)]
    event = dict(changes=edges(t,clip["raw_target"],anchor),partial_after=True)
    result = response.estimate_response(clip,event,sim)
    for row in result["joints"]:
        if row["joint"].endswith("_foot_joint"):
            for trace in ("real","sim"):
                if row[trace].get("channel") == "q":
                    row[trace] = dict(status="wheel_position_unusable",delay_ms=None,interval_ms=None)
    present = {row["joint"] for row in result["joints"]}
    for name in dyn.JOINTS:
        if name not in present:
            empty = dict(status="no_quiet_edge" if not name.endswith("_foot_joint")
                         else "no_quiet_drive_edge", delay_ms=None,interval_ms=None)
            result["joints"].append(dict(joint=name,command_ns=None,real=empty,sim=empty))
    return result


def observe(w, meta, anchor, seconds):
    if not np.array_equal(w["joint_names"], dyn.JOINTS) or not np.array_equal(w["target_fields"], dyn.TARGET_FIELDS):
        raise ValueError("unexpected extraction schema")
    end = anchor+seconds*NS if seconds else meta["tail"]["window"]["end_board_ns"]
    checks = dict(anchor_ns=anchor, end_ns=end)
    try:
        t0 = init_time(w, meta, anchor)
        checks.update(t0_ns=t0, **audit(w, anchor, end))
        inputs = dyn.inputs(dict(w, t0_ns=t0, t1_ns=end))
        m = inputs[5]
        check_imu(m["tu"], m["imu"])
        start = inputs[7]
        check_heart(w["raw_target"][start:start+len(inputs[3]), :, 6])
        checks["mit_heart_mod200"] = True
        if checks["issues"]:
            raise ValueError("recording gap or joint error")
    except ValueError as exc:
        return dict(checks, error=str(exc)), None
    return dict(checks, initial_ages_ns=inputs[6]), inputs


def compare(meta, anchor, real, sim):
    x = sim["t_ns"]-anchor
    tj, tu = real["tj"]-anchor, real["tu"]-anchor
    J, I = tj>=0, tu>=0
    section = {k:v[I if k in ("tu","imu") else J] for k,v in real.items()}
    metrics = score(section, sim)
    predicted_q = quaternion_at(x, sim["quat_xyzw"], tu[I])
    real_yaw, real_tilt, _ = euler(real["imu"][I,6:10])
    syaw, stilt, project = euler(predicted_q)
    syaw -= syaw[0]
    real_yaw -= real_yaw[0]
    if project.min() < .1:
        raise ValueError("yaw singularity")
    sample = lambda v, times: np.stack([np.interp(times, x, a) for a in v.T], axis=1)
    q = sample(sim["q"],tj[J])
    dq = sample(sim["dq"],tj[J])
    qerr = q[:,LEG]-section["q"][:,LEG]
    werr = dq[:,~LEG]-section["dq"][:,~LEG]
    summary = dict(leg_q_rmse_rad=float(rmse(qerr)), wheel_dq_rmse_rad_s=float(rmse(werr)),
                   gyro_z_rmse_rad_s=metrics["imu"]["gyro_axis_rmse_rad_s"][2],
                   tilt_rmse_deg=float(rmse(stilt-real_tilt)),
                   tilt_error_max_deg=float(abs(stilt-real_tilt).max()),
                   yaw_rmse_deg=float(rmse(syaw-real_yaw)),
                   tilt_real_max_deg=float(real_tilt.max()), tilt_sim_max_deg=float(stilt.max()))
    curves = dict(imu_ns=tu[I], state_ns=tj[J], real_q=section["q"][:,LEG], sim_q=q[:,LEG],
                  real_wheel=section["dq"][:,~LEG], sim_wheel=dq[:,~LEG],
                  real_tilt=real_tilt, sim_tilt=stilt, real_yaw=real_yaw, sim_yaw=syaw,
                  real_gyro_z=section["imu"][:,5], sim_gyro_z=sample(sim["gyro"],tu[I])[:,2])
    # Wheel encoder position is clamped. Exclude it from position scores.
    metrics.pop("aggregate")
    for joint in dyn.JOINTS:
        if joint.endswith("_foot_joint"):
            metrics["by_joint"][joint].pop("q_rmse_rad")
    if meta["kind"] == "turn":
        tail = meta["tail"]
        timeline = tu[I]
        zero = tail["zero_echo_board_ns"]-anchor
        late = timeline >= tail["window"]["start_board_ns"]-anchor
        if timeline[0] != 0 or timeline[-1]+anchor != tail["window"]["end_board_ns"]:
            raise ValueError("missing turn endpoints")
        real_end, sim_end = [float(np.median(yaw[late])) for yaw in (real_yaw, syaw)]
        if int(late.sum()) != tail["window"]["samples"] or abs(real_end-tail["measured_yaw_deg"])>1e-4:
            raise ValueError("independent IMU tail mismatch")
        real_change, sim_change = [float(final-np.interp(zero, timeline, yaw))
                                    for yaw, final in ((real_yaw,real_end),(syaw,sim_end))]
        pre = (tu>=x[0]) & (tu<=0)
        _, pre_tilt, _ = euler(quaternion_at(x, sim["quat_xyzw"], tu[pre]))
        _, pre_real, _ = euler(real["imu"][pre,6:10])
        summary.update(real_end_deg=real_end, sim_end_deg=sim_end, error_deg=sim_end-real_end,
                       real_delta_after_zero_deg=real_change, sim_delta_after_zero_deg=sim_change,
                       zero_s=zero/NS, real_tilt_start_deg=float(real_tilt[0]), sim_tilt_start_deg=float(stilt[0]),
                       pre_tilt_error_max_deg=float(abs(pre_tilt-pre_real).max()),
                       pre_tilt_rmse_deg=float(rmse(pre_tilt-pre_real)))
        summary["screen_failures"] = turn_issues(sim_end-real_end,summary["yaw_rmse_deg"],
            max(summary["pre_tilt_error_max_deg"],summary["tilt_error_max_deg"]),real_change,sim_change)
        curves.update(pre_ns=tu[pre], sim_pre=pre_tilt, real_pre=pre_real)
    return dict(summary=summary, details=metrics), curves


def evaluate(job):
    path, dest, i, seconds, cfg = job
    meta = json.loads(path.read_bytes())
    npz = path.with_suffix(".npz")
    if sha(npz) != meta["native_sha256"]:
        raise ValueError("changed native data")
    with np.load(npz, allow_pickle=False) as f:
        w = dict(f)
    anchor = meta["anchors"][i]
    label = path.stem+(f"-{i+1}-{seconds}s" if seconds else "")
    checks, inputs = observe(w, meta, anchor, seconds)
    report = dict(capture_id=meta["capture_id"],kind=meta["kind"],audit=checks,
                  input_sha256=meta["native_sha256"], models={})
    if inputs is not None:
        factory = dyn.load_model(meta["urdf"])
        if factory.sources["urdf_sha256"] != meta["urdf_sha256"]:
            raise ValueError("changed model")
        profiles = PROFILES + (("flat_visual", "support") if seconds else ())
        for profile in profiles:
            robot = model(factory, profile) if profile in PROFILES else support_model(factory, profile, cfg)
            sim = dyn.simulate(robot, *inputs[:5])
            result, curves = compare(meta, anchor, inputs[5], sim)
            result["response"] = timing(w,inputs,sim,anchor)
            dest_file = dest/f"{label}-{profile}.npz"
            np.savez_compressed(dest_file, **curves)
            report["models"][profile] = dict(result, fingerprint=dyn.model_fingerprint(robot),
                        curves_sha256=sha(dest_file), curves=dest_file.name)
    write(dest/(label+".json"),report)
    print(label, checks.get("error","ok"), flush=True)
    return label,report


def main(source, dest):
    dest.mkdir(parents=True, exist_ok=False)
    jobs = []
    sources = {p:json.loads(p.read_bytes()) for p in sorted(source.glob("*.json"))}
    check_partition(sources.values())
    if len({meta["urdf_sha256"] for meta in sources.values()}) != 1:
        raise ValueError("model mismatch")
    for meta in sources.values():
        for filename, digest in meta["sha256"].items():
            if sha(Path(filename)) != digest:
                raise ValueError(f"changed source {filename}")
    first = sources[source/"A.json"]
    anchor = first["anchors"][0]
    if sha(source/"A.npz") != first["native_sha256"]:
        raise ValueError("changed calibration recording")
    with np.load(source/"A.npz", allow_pickle=False) as f:
        w = dict(f)
    audit_a1, valid = observe(w, first, anchor, 6)
    if valid is None:
        raise ValueError(audit_a1)
    pitch = inferred_pitch(w["raw_imu_send_ns"]-anchor, w["raw_imu"])
    cfg = support_config(first["urdf"], pitch, anchor, first["native_sha256"])
    write(dest/"support_A1.json",cfg)
    for path,meta in sources.items():
        for i in range(len(meta["anchors"])):
            for seconds in ((6,9) if meta["kind"] == "stand" else (0,)):
                jobs.append((path,dest,i,seconds,cfg))
    if not jobs:
        raise ValueError("missing experiment")
    with ProcessPoolExecutor(max_workers=6) as pool:
        results = dict(pool.map(evaluate, jobs))
    write(dest/"results.json", dict(mujoco=dyn.mj.__version__, step_ns=dyn.STEP_NS,
           code={p.name:sha(p) for p in [*HERE.glob("*.py"), Path(dyn.__file__),
                  Path(response.__file__), Path(sys.modules["dynamics_score"].__file__), Path(sys.modules["replay_right_ground"].__file__)]},
           results=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.inputs,args.output)
