"""Isolated sensitivity test for the P30W underside during the recorded stand-up."""
import hashlib
from dataclasses import replace
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np


def inferred_pitch(offset_ns, imu):
    start, stop = 1_500_000_000, 3_000_000_000
    mask = (offset_ns >= start) & (offset_ns <= stop)
    times = offset_ns[mask]
    if (len(times) < 2 or times[0]-start > 10_000_000 or stop-times[-1] > 10_000_000
            or np.any(np.diff(times) <= 0) or np.any(np.diff(times) > 10_000_000)):
        raise ValueError("missing support calibration interval")
    q = imu[mask,6:10]
    norm = np.linalg.norm(q, axis=1, keepdims=True)
    if not np.isfinite(norm).all() or np.max(abs(norm-1)) > .05:
        raise ValueError("invalid calibration attitude")
    x,y,z,w = (q/norm).T
    return float(np.median(np.arcsin(np.clip(2*(y*w-x*z), -1., 1.))))


def support_config(src, pitch, anchor, digest):
    mesh = Path(src).parent/"data/meshes/meshes_simplify/TRUNK.STL"
    dtype = [("norm","<3f4"),("vertices","<f4",(3,3)),("attribute","<u2")]
    triangles = np.fromfile(mesh,offset=84,dtype=dtype)
    if not len(triangles) or int.from_bytes(mesh.read_bytes()[80:84],"little") != len(triangles):
        raise ValueError("truncated STL")
    return dict(a1_board_ns=anchor, a_sha256=digest, pitch_rad=pitch, pitch_deg=float(np.degrees(pitch)),
                visual_min_z_m=float(triangles["vertices"][:,:,2].min()), visual_file=str(mesh),
                visual_sha256=hashlib.sha256(mesh.read_bytes()).hexdigest())


def support_model(robot, profile, cfg):
    import dynamics as dyn
    src = Path(robot.sources["urdf"])
    xml = dyn.model_xml(ET.parse(src).getroot(), src.with_suffix(".xml"), src.with_name("scene.xml"))
    root = ET.fromstring(xml)
    belly = root.find(".//worldbody//geom[@name='base_link_0']")
    size = np.fromstring(belly.get("size"),sep=" ")
    pos = np.fromstring(belly.get("pos"),sep=" ")
    if not (np.allclose(size,[.2,.13,.1]) and np.allclose(pos,[0,0,-.01])):
        raise ValueError("unexpected belly")
    if profile == "flat_visual":
        # Keep the top surface fixed. Use the visual minimum to set only the bottom.
        top = pos[2]+size[2]
        size[2] = (top-cfg["visual_min_z_m"])/2
        pos[2] = top-size[2]
        belly.set("size"," ".join(map(str,size)))
        belly.set("pos"," ".join(map(str,pos)))
    elif profile == "support":
        # Rotate the collision box relative to the body. No changes to IMU or base state.
        belly.set("euler",f"0 {-cfg['pitch_rad']} 0")
    else:
        raise ValueError(profile)
    spec = ET.tostring(root,encoding="unicode")
    m = dyn.mj.MjModel.from_xml_string(spec)
    if not all(np.array_equal(getattr(robot.model,key),getattr(m,key)) for key in
               ("body_mass","body_inertia","jnt_axis","dof_damping","dof_frictionloss","actuator_gear")):
        raise ValueError("unexpected inertia or drive change")
    return replace(robot, model=m, sources=dict(robot.sources,
                   generated_mjcf_sha256=hashlib.sha256(spec.encode()).hexdigest()))
