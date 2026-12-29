"""Rebuild the local numeric test fixture from archived, validated SR9 data (offline)."""

import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as et

import mujoco as mj
import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "unit_tests/task_p30w_sim_real/intake"))
from replay_group import _load

source = (
    root
    / "实验/P30W_运动采集/步控_20261212T022002_376950376Z/离线仿真/跨场同指令验证_01"
)
out = root / "Tools/p30w_motion/core_v01"
card, models = _load(source)
m = models["ref_j"].model


def vec(a):
    return " ".join(map(str, a.tolist()))


def make_plant():
    # Only numeric mechanics. No meshes, policy assets, cutoffs or controller files.
    doc = et.Element("mujoco", model="RoboMotion_HW0D3_SR9")
    add = et.SubElement
    add(doc, "compiler", angle="radian")
    add(
        doc,
        "option",
        timestep="0.0005",
        cone="elliptic",
        impratio="100",
        solver="Newton",
        iterations="200",
        tolerance="1e-12",
    )
    world = add(doc, "worldbody")
    bodies = [world]
    for b in range(1, m.nbody):
        body = add(
            bodies[m.body_parentid[b]],
            "body",
            name=m.body(b).name,
            pos=vec(m.body_pos[b]),
        )
        bodies.append(body)
        add(
            body,
            "inertial",
            pos=vec(m.body_ipos[b]),
            quat=vec(m.body_iquat[b]),
            mass=str(m.body_mass[b]),
            diaginertia=vec(m.body_inertia[b]),
        )
        if b == 1:
            add(body, "freejoint")
            add(body, "site", name="imu", size=".01")
            continue
        j = m.body_jntadr[b]
        v = m.jnt_dofadr[j]
        add(
            body,
            "joint",
            name=m.joint(j).name,
            axis=vec(m.jnt_axis[j]),
            range=vec(m.jnt_range[j]),
            ref=str(m.qpos0[m.jnt_qposadr[j]]),
            damping=str(m.dof_damping[v]),
            armature=str(m.dof_armature[v]),
            frictionloss=str(m.dof_frictionloss[v]),
            solreffriction=vec(m.dof_solref[v]),
            solimpfriction=vec(m.dof_solimp[v]),
            solreflimit=vec(m.jnt_solref[j]),
            solimplimit=vec(m.jnt_solimp[j]),
        )
    colors = {
        "foot": ".08 .14 .20 1",
        "calf": ".12 .50 .54 1",
        "thigh": ".46 .62 .68 1",
        "link": ".82 .87 .93 1",
        "floor": ".22 .25 .28 1",
    }
    for i in range(m.ngeom):
        g = m.geom(i)
        part = g.name.split("_")[1] if i else "floor"
        add(
            bodies[m.geom_bodyid[i]],
            "geom",
            name=g.name,
            type={0: "plane", 5: "cylinder", 6: "box"}[int(m.geom_type[i])],
            pos=vec(g.pos),
            size=vec(g.size),
            quat=vec(g.quat),
            conaffinity=str(m.geom_conaffinity[i]),
            contype=str(m.geom_contype[i]),
            condim=str(m.geom_condim[i]),
            friction=vec(g.friction),
            solref=vec(g.solref),
            rgba=colors[part],
        )
    act = add(doc, "actuator")
    for i in range(m.nu):
        add(
            act,
            "motor",
            name=m.actuator(i).name,
            joint=m.joint(m.actuator_trnid[i, 0]).name,
            ctrlrange=vec(m.actuator_ctrlrange[i]),
        )
    sensor = add(doc, "sensor")
    add(sensor, "framequat", objtype="site", objname="imu", name="body-orientation")
    add(sensor, "gyro", site="imu", name="body-angular-velocity")
    add(sensor, "accelerometer", site="imu", name="body-linear-acceleration")
    et.indent(doc)
    return et.tostring(doc, encoding="unicode") + "\n"


xml = make_plant()
copy = mj.MjModel.from_xml_string(xml)
for name in [
    "body_mass",
    "body_pos",
    "body_inertia",
    "body_iquat",
    "body_ipos",
    "qpos0",
    "jnt_axis",
    "jnt_range",
    "jnt_limited",
    "dof_frictionloss",
    "dof_damping",
    "dof_armature",
    "geom_pos",
    "geom_quat",
    "geom_size",
    "geom_condim",
    "geom_contype",
    "geom_conaffinity",
    "geom_solref",
    "geom_friction",
    "actuator_gear",
    "actuator_ctrlrange",
    "actuator_trnid",
]:
    np.testing.assert_allclose(
        getattr(copy, name), getattr(m, name), atol=1e-12, rtol=0
    )
data = {
    k: card[k]
    for k in (
        "effective_parameters",
        "sr9_fixed_sha256",
        "sr8_frozen_sha256",
        "urdf_sha256",
    )
}
data.update(
    xml_sha256=hashlib.sha256(xml.encode()).hexdigest(),
    profile=card["profiles"]["ref_j"],
    effort_limits=dict(zip(card["joints"], models["ref_j"].limits.tolist())),
)
for name, content in [
    ("plant.xml", xml),
    ("plant.json", json.dumps(data, indent=2) + "\n"),
]:
    dest = out / name
    if dest.exists():
        assert dest.read_text() == content
    else:
        dest.write_text(content)
print(data["xml_sha256"], "verified mechanical arrays")
