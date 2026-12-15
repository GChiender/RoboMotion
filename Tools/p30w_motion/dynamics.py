"""Offline P30W floating-base forward dynamics using recorded low-level MIT commands."""

import argparse
import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import mujoco as mj
import numpy as np
from dynamics_score import score
from replay import IMU_FIELDS, JOINTS, TARGET_FIELDS, field_order, file_digest, load_urdf

# Same stream continuity limits as prepare.py, whose import requires the capture SDK.
MAX_GAP_NS = {"state": 4_000_000, "target": 4_000_000, "imu": 10_000_000}
SENSOR = {"acc": "body-linear-acceleration", "gyro": "body-angular-velocity", "quat": "body-orientation"}
STEP_NS = 500_000
MAX_DELAY_MS = 40
MAX_EXTRA_DAMPING = 1.0  # additional passive joint viscosity, N m s/rad


class IneligibleWindow(ValueError):
    """The local data cannot support a continuous same-command comparison."""


@dataclass
class Robot:
    model: mj.MjModel
    limits: np.ndarray
    sources: dict


def model_fingerprint(robot):
    """Bind a profile to source contents, replay equations, solver and integration step."""
    value = {
        "source_sha256": sorted(robot.sources["sha256"].values()),
        "generated_mjcf_sha256": robot.sources["generated_mjcf_sha256"],
        "torque_limits_nm": robot.limits.tolist(),
        "joint_order": list(JOINTS),
        "dynamics_sha256": file_digest(Path(__file__)),
        "mujoco_version": mj.__version__,
        "step_ns": STEP_NS,
    }
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def model_xml(urdf, native, scene):
    """Use vendor MJCF joints, actuation and IMU, with primitives from the selected URDF."""
    robot = ET.parse(native).getroot()
    world = ET.parse(scene).getroot()
    if native.name not in [inc.get("file") for inc in world.findall("include")]:
        raise ValueError("Selected scene does not reference the companion MJCF")
    compiler = robot.find("compiler")
    if compiler is None or compiler.get("angle", "degree") != "radian" or compiler.get("eulerseq") != "XYZ":
        raise ValueError("Expected vendor MJCF radians and extrinsic XYZ axes")
    compiler.attrib.pop("meshdir", None)
    for assets in robot.findall("asset"):
        robot.remove(assets)
    floor = world.find("worldbody/geom[@name='floor']")
    if floor is None or floor.get("type") != "plane":
        raise ValueError("Expected a flat floor in the vendor scene")
    floor.attrib.pop("material", None)
    robot.find("worldbody").insert(0, floor)
    for body in robot.findall(".//worldbody//body"):
        link = urdf.find(f"link[@name='{body.get('name')}']")
        if link is None:
            raise ValueError(f"Missing URDF body {body.get('name')}")
        for geom in body.findall("geom"):
            body.remove(geom)
        for i, col in enumerate(link.findall("collision")):
            shape = col.find("geometry")[0]
            origin = col.find("origin")
            if shape.tag == "box":
                size = np.fromstring(shape.attrib["size"], sep=" ") / 2
            elif shape.tag == "cylinder":
                size = [float(shape.attrib["radius"]), float(shape.attrib["length"]) / 2]
            else:
                raise ValueError(f"Unsupported URDF collision shape {shape.tag}")
            ET.SubElement(
                body,
                "geom",
                name=f"{link.attrib['name']}_{i}",
                type=shape.tag,
                pos=origin.get("xyz", "0 0 0") if origin is not None else "0 0 0",
                euler=origin.get("rpy", "0 0 0") if origin is not None else "0 0 0",
                size=" ".join(map(str, size)),
                attrib={"class": "collision"},
            )
    return ET.tostring(robot, encoding="unicode")


def inertia(model, b):
    rotation = np.empty(9)
    mj.mju_quat2Mat(rotation, model.body_iquat[b])
    rotation = rotation.reshape(3, 3)
    return (rotation * model.body_inertia[b]) @ rotation.T


def check_physics(model, reference):
    def match(a, b, label):
        if not np.allclose(a, b, rtol=0, atol=1e-9):
            raise ValueError(f"URDF/MJCF mismatch in {label}")

    if (
        model.nbody != reference.nbody
        or model.njnt != 17
        or model.nu != 16
        or model.jnt_type[0] != mj.mjtJoint.mjJNT_FREE
        or model.body(model.jnt_bodyid[0]).name != "base_link"
    ):
        raise ValueError("Expected a floating base and the 16 P30W motors")
    for i in range(1, model.nbody):
        name = model.body(i).name
        j = reference.body(name).id
        if model.body(model.body_parentid[i]).name != reference.body(reference.body_parentid[j]).name:
            raise ValueError(f"URDF/MJCF parent mismatch for {name}")
        for key in ("body_mass", "body_ipos", "body_geomnum"):
            match(getattr(model, key)[i], getattr(reference, key)[j], f"{name} {key}")
        if name != "base_link":
            for key in ("body_pos", "body_quat"):
                match(getattr(model, key)[i], getattr(reference, key)[j], f"{name} {key}")
        match(inertia(model, i), inertia(reference, j), f"{name} inertia")
        for k in range(model.body_geomnum[i]):
            g, h = model.body_geomadr[i] + k, reference.body_geomadr[j] + k
            for key in ("geom_type", "geom_size", "geom_pos", "geom_quat"):
                match(getattr(model, key)[g], getattr(reference, key)[h], f"{name} {key}")
    for name in JOINTS:
        a, b = model.joint(name).id, reference.joint(name).id
        for key in ("jnt_type", "jnt_axis", "jnt_pos", "jnt_limited", "jnt_range"):
            match(getattr(model, key)[a], getattr(reference, key)[b], f"{name} {key}")
        motor = model.actuator("motor_" + name)
        if model.body(model.jnt_bodyid[a]).name != reference.body(reference.jnt_bodyid[b]).name:
            raise ValueError(f"URDF/MJCF joint body mismatch for {name}")
        if motor.trnid[0] != a or motor.gear[0] != 1 or motor.gainprm[0] != 1:
            raise ValueError(f"Expected a unit torque motor for {name}")
    site = model.site("imu")
    match(site.pos, [0, 0, 0], "IMU position")
    match(site.quat, [1, 0, 0, 0], "IMU quaternion")
    if model.body(int(site.bodyid[0])).name != "base_link":
        raise ValueError("Expected an IMU at the base_link origin")
    for field, kind in (
        ("acc", mj.mjtSensor.mjSENS_ACCELEROMETER),
        ("gyro", mj.mjtSensor.mjSENS_GYRO),
        ("quat", mj.mjtSensor.mjSENS_FRAMEQUAT),
    ):
        sensor = model.sensor(SENSOR[field])
        if sensor.objid[0] != site.id or sensor.type[0] != kind:
            raise ValueError(f"Incorrect vendor IMU {field} sensor")
    floor = model.geom("floor")
    match(floor.pos, [0, 0, 0], "floor origin")
    match(floor.quat, [1, 0, 0, 0], "floor orientation")
    if model.opt.integrator != mj.mjtIntegrator.mjINT_EULER:
        raise ValueError("Pre-step sensor sampling requires the vendor Euler integrator")


def load_model(urdf):
    urdf = Path(urdf).resolve()
    assets = next((p for p in urdf.parents if p.name == "latentos_assets"), None)
    if assets is None:
        raise ValueError("Select the URDF in the matching latentos_assets robot package")
    info = assets.parent / "latentos_config" / urdf.parent.relative_to(assets) / "robot/joint_info.yaml"
    native, scene = urdf.with_suffix(".xml"), urdf.with_name("scene.xml")
    root = ET.parse(urdf).getroot()
    xml = model_xml(root, native, scene)
    model = mj.MjModel.from_xml_string(xml)
    check_physics(model, load_urdf(urdf))
    # PyYAML lives in the capture interpreter. The simulation interpreter needs only NumPy/MuJoCo.
    decode = "import json,sys,yaml;print(json.dumps(yaml.safe_load(open(sys.argv[1]))['config']))"
    rows = json.loads(subprocess.check_output(["/usr/bin/python3", "-c", decode, str(info)]))
    config = {row["name"]: row for row in rows}
    if set(config) != set(JOINTS) or len(rows) != len(JOINTS):
        raise ValueError("Unexpected hardware joint names in joint_info.yaml")
    limits = []
    for n in JOINTS:
        limit = float(root.find(f"joint[@name='{n}']/limit").attrib["effort"])
        if (
            not np.isfinite(limit)
            or limit <= 0
            or config[n]["physical_limits"]["effort"] != limit
            or abs(config[n]["scale"]) != 1
        ):
            raise ValueError(f"URDF/hardware torque limit or scale mismatch for {n}")
        limits.append(limit)
    sources = {str(p): file_digest(p) for p in (urdf, native, scene, info)}
    return Robot(
        model,
        np.array(limits),
        {
            "sha256": sources,
            "urdf": str(urdf),
            "urdf_sha256": sources[str(urdf)],
            "generated_mjcf_sha256": hashlib.sha256(xml.encode()).hexdigest(),
        },
    )


def stream_interval(w, key, t0, t1):
    prefix = "" if key == "state" else "raw_" + key + "_"
    times = w[prefix + "send_ns"]
    host = w[prefix + "mono_ns"]
    if (
        times.ndim != 1
        or not len(times)
        or times.dtype != np.int64
        or host.shape != times.shape
        or host.dtype != np.int64
        or np.any(times <= 0)
        or np.any(host <= 0)
        or np.any(np.diff(times) <= 0)
        or np.any(np.diff(host) < 0)
    ):
        raise IneligibleWindow(f"{key}: missing frames or ambiguous publication/receive clock")
    i, stop = times.searchsorted([t0, t1], side="right")
    start = int(i) - 1
    if start < 0 or not stop:
        raise IneligibleWindow(f"{key}: missing causal initial sample")
    selection = slice(start, int(stop))
    t, h = times[selection], host[selection]
    limit = MAX_GAP_NS[key]
    if (
        t0 - t[0] > limit
        or t1 - t[-1] > limit
        or np.any(np.diff(t) > limit)
        or np.any(np.diff(h) > 20_000_000)
    ):
        raise IneligibleWindow(f"{key}: missing coverage or stream gap")
    for suffix in ("valid", "epoch"):
        name = key + "_" + suffix
        if name in w:
            flags = w[name]
            if flags.shape != times.shape:
                raise IneligibleWindow(f"{name}: length differs from native stream")
            flags = flags[selection]
            if suffix == "valid" and (flags.dtype != np.bool_ or not flags.all()):
                raise IneligibleWindow(f"{key}: invalid measurement")
            if suffix == "epoch" and np.any(flags != flags[0]):
                raise IneligibleWindow(f"{key}: change of continuity epoch")
    return selection, t, h


def inputs(w, *, start_ns=None, history_ns=0):
    if "dynamics_eligible" in w and not bool(w["dynamics_eligible"]):
        raise IneligibleWindow(str(w["dynamics_reason"]) if "dynamics_reason" in w else "Incomplete event")
    t0, t1 = int(w["t0_ns"] if start_ns is None else start_ns), int(w["t1_ns"])
    if t0 <= 0 or t1 <= t0:
        raise IneligibleWindow("Empty or invalid window")
    joints = field_order(w["joint_names"], JOINTS, "joint_names")
    cols = field_order(w["target_fields"], TARGET_FIELDS, "target_fields")
    icols = field_order(w["imu_fields"], IMU_FIELDS, "imu_fields")
    sj, tj, hj = stream_interval(w, "state", t0, t1)
    su, tu, hu = stream_interval(w, "imu", t0, t1)
    sc, tc, hc = stream_interval(w, "target", t0, t1)
    if (
        hj[0] < max(hu[0], hc[0])
        or hj[0] - min(hu[0], hc[0]) > 20_000_000
        or abs(int(hj[-1]) - int(hu[-1])) > 20_000_000
        or abs(int(hj[-1]) - int(hc[-1])) > 20_000_000
    ):
        raise IneligibleWindow("Required initial/final streams lack causal host coverage")
    for stream, first, received in (("imu", su.start, hu[0]), ("target", sc.start, hc[0])):
        if received == hj[0]:
            order_key = "raw_" + stream + "_order"
            if (
                order_key not in w
                or "state_order" not in w
                or w[order_key][first] >= w["state_order"][sj.start]
            ):
                raise IneligibleWindow(f"{stream}: initial packet receipt order is ambiguous or late")
    # These are the recorded P30W driver's nominal status and zero-error codes.
    for field, nominal in (("err_num", 0), ("state_num", 4096)):
        if field in w:
            flags = w[field][sj]
            if flags.shape != (len(tj), len(joints)) or not np.all(flags == nominal):
                raise IneligibleWindow(f"Non-nominal joint feedback {field} in the integration window")
    target_age = int(t0 - tc[0])
    if history_ns:
        # Validate the full command prehistory in the same continuity epoch.
        sc, tc, _ = stream_interval(w, "target", t0 - history_ns, t1)
    q = w["q"][sj][:, joints]
    dq = w["dq"][sj][:, joints]
    tau = w["tau"][sj][:, joints]
    imu = w["raw_imu"][su][:, icols]
    # Make compact command-only storage so the integrator never receives future measurement rows.
    target = w["raw_target"][sc][:, joints][:, :, cols[:6]]
    if (
        q.shape != (len(tj), 16)
        or dq.shape != q.shape
        or tau.shape != q.shape
        or imu.shape != (len(tu), 10)
        or target.shape != (len(tc), 16, 6)
        or not all(np.isfinite(a).all() for a in (q, dq, tau, imu, target))
    ):
        raise IneligibleWindow("Incomplete or nonfinite native data")
    if np.any(abs(np.linalg.norm(imu[:, 6:10], axis=1) - 1) > 0.05):
        raise IneligibleWindow("Invalid IMU quaternion")
    if np.any(abs(np.diff(q, axis=0)) >= np.pi):
        raise IneligibleWindow("Joint encoder discontinuity")
    if len(tj) < 2 or len(tu) < 2 or np.any(target[:, :, 3:] < 0):
        raise IneligibleWindow("Insufficient observations or invalid MIT gains/limits")
    initial = {"q": q[0].copy(), "dq": dq[0].copy(), "imu": imu[0].copy()}
    measured = {"tj": tj, "tu": tu, "q": q, "dq": dq, "tau": tau, "imu": imu}
    ages = {"state": int(t0 - tj[0]), "imu": int(t0 - tu[0]), "target": target_age}
    return t0, t1, initial, tc, target, measured, ages, sc.start


def ground_height(model, data):
    # Exact downward support for the selected rotated boxes and cylinders.
    heights = []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] == 0:
            continue
        axis = data.geom_xmat[g].reshape(3, 3)[2]
        size = model.geom_size[g]
        if model.geom_type[g] == mj.mjtGeom.mjGEOM_BOX:
            extent = np.abs(axis) @ size
        else:
            extent = size[0] * np.linalg.norm(axis[:2]) + size[1] * abs(axis[2])
        heights.append(data.geom_xpos[g, 2] - extent)
    return -min(heights)


def parameter_arrays(parameters):
    if parameters is None:
        return np.zeros(16, dtype=np.int64), np.zeros(16)
    if set(parameters) != set(JOINTS):
        raise ValueError("Calibration must contain exactly the 16 named axes")
    fields = ("delay_ms", "extra_damping_nm_s_rad")
    for name in JOINTS:
        if set(parameters[name]) != set(fields) or any(
            type(parameters[name][key]) not in (int, float) for key in fields
        ):
            raise ValueError(f"Invalid calibration parameters for {name}")
    values = np.asarray([[parameters[n][f] for f in fields] for n in JOINTS])
    if (
        not np.isfinite(values).all()
        or np.any(values < 0)
        or np.any(values > [MAX_DELAY_MS, MAX_EXTRA_DAMPING])
    ):
        raise ValueError("Effective command delay or additional damping outside calibration bounds")
    return np.rint(values[:, 0] * 1e6).astype(np.int64), values[:, 1]


def simulate(robot, t0, t1, initial, cmd_times, cmd, parameters=None):
    """Advance only from the initial measurement and the issued MIT stream on the board clock."""
    delay_ns, drag = parameter_arrays(parameters)
    if len(cmd_times) == 0 or int(cmd_times[0]) > t0 - int(delay_ns.max()):
        raise IneligibleWindow("Missing causal command history for the requested delay")
    model = copy.copy(robot.model)  # timestep and per-DOF damping are private to this replay
    d = mj.MjData(model)
    ids = [model.joint(n).id for n in JOINTS]
    qi, vi = model.jnt_qposadr[ids], model.jnt_dofadr[ids]
    model.dof_damping[vi] += drag
    ai = [model.actuator("motor_" + n).id for n in JOINTS]
    sensors = {key: d.sensor(name).data for key, name in SENSOR.items()}
    d.qpos[:3] = 0
    quaternion = initial["imu"][[9, 6, 7, 8]]
    d.qpos[3:7] = quaternion / np.linalg.norm(quaternion)
    d.qvel[3:6] = initial["imu"][3:6]
    d.qpos[qi], d.qvel[vi] = initial["q"], initial["dq"]
    mj.mj_kinematics(model, d)
    d.qpos[2] = ground_height(model, d)
    transitions = np.any(cmd[1:] != cmd[:-1], axis=2)
    changed = np.unique(
        np.concatenate([cmd_times[1:][transitions[:, j]] + delay_ns[j] for j in range(len(JOINTS))])
    )
    changed = changed[(changed >= t0) & (changed <= t1)]
    grid = np.unique(np.r_[np.arange(t0, t1, STEP_NS, dtype=np.int64), changed, np.int64(t1)])
    index = cmd_times.searchsorted(grid, "right") - 1
    effective = None
    joint_indices = np.arange(len(JOINTS))
    if delay_ns.any():
        effective = cmd_times.searchsorted(grid[:, None] - delay_ns, "right") - 1
    outputs = {
        k: np.empty((len(grid), n))
        for k, n in (
            ("q", 16),
            ("dq", 16),
            ("tau", 16),
            ("acc", 3),
            ("gyro", 3),
            ("quat_xyzw", 4),
            ("base_xyz", 3),
        )
    }
    for i, ci in enumerate(index):
        q, dq = d.qpos[qi], d.qvel[vi]
        active = cmd[ci] if effective is None else cmd[effective[i], joint_indices]
        pos, vel, ff, kp, kd, maximum = active.T
        cap = np.minimum(maximum, robot.limits)
        d.ctrl[ai] = np.clip(ff + kp * (pos - q) + kd * (vel - dq), -cap, cap)
        outputs["q"][i], outputs["dq"][i], outputs["base_xyz"][i] = q, dq, d.qpos[:3]
        if i + 1 < len(grid):
            model.opt.timestep = (grid[i + 1] - grid[i]) * 1e-9
            mj.mj_step(model, d)  # Euler leaves sensors/actuator forces at the pre-integration state.
        else:
            mj.mj_forward(model, d)
        outputs["tau"][i] = d.actuator_force[ai]
        outputs["acc"][i], outputs["gyro"][i] = sensors["acc"], sensors["gyro"]
        outputs["quat_xyzw"][i] = sensors["quat"][[1, 2, 3, 0]]
    if any(w.number for w in d.warning) or not all(np.isfinite(v).all() for v in outputs.values()):
        raise RuntimeError("Nonfinite dynamics or MuJoCo integration warning")
    if abs(d.time - (t1 - t0) * 1e-9) > 1e-8:
        raise RuntimeError("Simulation clock did not reach the last window timestamp")
    if effective is not None:
        outputs["effective_command_index"] = effective
    return dict(
        t_ns=grid,
        command_index=index,
        command_change=np.isin(grid, changed),
        joint_names=np.asarray(JOINTS),
        **outputs,
    )


def run(window, urdf, output):
    try:
        t0, t1, initial, tc, target, measured, ages, offset = inputs(window)
    except IneligibleWindow:
        raise
    except (KeyError, IndexError, ValueError, TypeError) as exc:
        raise IneligibleWindow(f"Incomplete or invalid window schema: {exc}") from exc
    robot = urdf if isinstance(urdf, Robot) else load_model(urdf)
    sim = simulate(robot, t0, t1, initial, tc, target)
    sim["command_index"] += offset
    report = score(measured, sim)
    report.update(
        t0_ns=t0,
        t1_ns=t1,
        integration_step_max_ns=STEP_NS,
        model=robot.sources,
        mujoco_version=mj.__version__,
        initial_sample_age_ns=ages,
        integration="Floating base on vendor flat floor. Initial q/dq, gyro and attitude from recording. "
        "World x/y and linear velocity set to zero, lowest URDF collision placed on floor. "
        "Zero command delay, unity-gear torque motors with MIT PD and hardware/command limits.",
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".dynamics-") as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        np.savez_compressed(stage / "sim.npz", **sim)
        (stage / "metrics.json").write_text(
            json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        )
        stage.rename(output)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--urdf", type=Path, required=True)
    p.add_argument("--window", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--check-model", action="store_true")
    args = p.parse_args()
    if args.check_model:
        print(json.dumps(load_model(args.urdf).sources, ensure_ascii=False))
        return 0
    if args.window is None or args.out is None:
        p.error("Provide --window and --out")
    try:
        with np.load(args.window, allow_pickle=False) as archive:
            run(archive, args.urdf, args.out)
    except IneligibleWindow as err:
        print(str(err), file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
