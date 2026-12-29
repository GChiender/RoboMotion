"""Closed-loop offline maneuvers at each original start in the 34 room layouts."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

from core_v01 import scenes
from core_v01.world import World
from .controller import Controller
from core_v01.__main__ import CASES, ZERO

ACTIONS = ("stand", "posture", *CASES)
WARMUP, MOTION, BRAKE, HOLD = 65, 150, .85, 100
SIT, RISE, STAND = 390, 510, 250


def cases():
    return product(scenes.layouts(), ACTIONS)


def yaw(q):
    w, x, y, z = q
    return np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))


def distance(world, action):
    """Ideal static scan along the requested body translation, not the current drift."""
    vx, vy = CASES[action][:2]
    data = world.data
    angle = yaw(data.qpos[3:7]) + math.atan2(vy, vx)
    fwd = np.array([math.cos(angle), math.sin(angle), 0.])
    side = np.array([-fwd[1], fwd[0], 0.])
    origin = np.array([*data.qpos[:2], .2])
    hit = np.empty(1, dtype=np.int32)
    return float(np.min([mj.mj_ray(world.model, data, origin + offset*side, fwd,
                                   scenes.STATIC, 1, -1, hit) for offset in scenes.OFFSETS]))


def request(action, i, reading):
    """Request, posture mode, first stop reason (latched by exercise)."""
    if i < 0:
        return ZERO, "stand", ""
    if action == "posture":
        return ZERO, "sit" if i < SIT else "stand", "time" if i >= SIT + RISE else ""
    if action == "stand":
        return ZERO, "stand", "time" if i >= STAND else ""
    if any(CASES[action][:2]):
        if reading is None or not math.isfinite(reading) or reading <= 0:
            return ZERO, "stand", "fault"
        if reading <= BRAKE:
            return ZERO, "stand", "range"
    if i >= MOTION:
        return ZERO, "stand", "time"
    return CASES[action], "walk", ""


def progressed(action, duration_ms, dx, dy, angle, z0, zmin, zend):
    """Directional regression checks scaled from the 3 s V0.1 motion tests."""
    if duration_ms <= 0 or z0 <= .45 or zend <= .4:
        return False
    if action == "posture":
        return zmin < .2 and abs(zend-z0) < .025
    if zmin <= .4:
        return False
    if action == "stand":
        return abs(zend-z0) < .025
    x, y, w = CASES[action]
    fraction = duration_ms / 3000
    if y:
        return dy * np.sign(y) > .15 * fraction and abs(dx) < min(.12, abs(dy))
    if w:
        return (angle * np.sign(w) > .38 * fraction
                and (not x or (dx > .4 * fraction and dy * w > 0)))
    return dx * np.sign(x) > .38 * fraction


def exercise(site, room, action, controller=None):
    """One new world per action. Retain the first gate and integrate two seconds longer."""
    world = World(xml_transform=lambda xml: scenes.room_xml(xml, room),
                  controller=controller if controller is not None else Controller())
    data = world.data
    contact = world.contact_callback = scenes.Contact(world.model)
    trace = {k: [] for k in ("cmd_ms", "command", "mode", "range_m", "pose", "state_vel",
                             "tilt_deg", "mit", "q", "dq", "imu", "saturation")}
    cmd = CASES.get(action, ZERO)
    if action not in ACTIONS:
        raise ValueError(action)
    stop, reason, failure = None, "", ""
    for i in range(-WARMUP, SIT + RISE + HOLD):
        s = distance(world, action) if any(cmd[:2]) else None
        if stop is None:
            c, mode, reason = request(action, i, s)
            if reason:
                stop = i
        else:
            c, mode = ZERO, "stand"
        world.step(c, mode)
        tilt = math.degrees(math.acos(np.clip(-world.gravity()[2], -1., 1.)))
        for k, value in zip(trace, (i*20, c, mode, np.nan if s is None else s,
                                    data.qpos[:7].copy(), data.qvel[:6].copy(), tilt,
                                    world.mit.copy(), data.qpos[world.qi], data.qvel[world.vi],
                                    data.sensordata.copy(), world.saturation.copy()), strict=True):
            trace[k].append(value)
        if contact.hit or tilt > 45:
            failure = "collision" if contact.hit else "tilt"
            break
        if stop is not None and i+1 == stop+HOLD:
            break

    a = {k: np.asarray(v) for k, v in trace.items()}
    a["names"] = np.asarray(world.names)
    a["state_ms"] = a["cmd_ms"] + 20
    a["imu_ms"] = a["state_ms"] - world.model.opt.timestep*1000
    pose = a["pose"]
    origin = min(len(pose), WARMUP) - 1
    xy = pose[:, :2]
    dx, dy = xy[-1] - xy[origin]
    angles = np.unwrap(yaw(pose[:, 3:7].T))
    angle = angles[-1] - angles[origin]
    clearance = scenes.min_clearance(room, xy)
    z = pose[:, 2]
    z_sit = z[WARMUP+SIT-1] if action == "posture" and len(z) >= WARMUP+SIT else None
    confirmed = after = None
    if stop is not None:
        j = WARMUP + stop
        after = np.linalg.norm(xy[j:]-xy[j-1], axis=1).max()
        for k in range(j+25, len(z)+1):
            if scenes.settled(a["state_vel"][k-25:k]):
                confirmed = (k-j) * 20
                break
    if not failure:
        if reason == "fault":
            failure = "sensor_fault"
        elif clearance <= 0:
            failure = "clearance"
        elif not progressed(action, stop * 20, dx, dy, angle, z[origin],
                            z_sit if z_sit is not None else z.min(), z[-1]):
            failure = "no_progress"
        elif not scenes.settled(a["state_vel"]) or (
            action == "stand" and not quiet(a["state_vel"][WARMUP:])
        ):
            failure = "unsettled"
    row = dict(site=site, label=room["label"], action=action, result=failure or "stopped",
               steps=len(z), reason=reason, stop_ms=stop*20 if stop is not None else None,
               confirm_delay_ms=confirmed, after_stop_peak_m=after, dx_m=dx, dy_m=dy,
               yaw_deg=math.degrees(angle), min_z_m=z.min(), sit_z_m=z_sit, final_z_m=z[-1],
               tilt_peak_deg=a["tilt_deg"].max(), clearance_m=clearance, contact=contact.hit,
               contact_ms=round(contact.time*1000 - 20*WARMUP, 6) if contact.hit else None,
               clipped_axis_steps=world.saturation.sum(), rear_hip_steps=world.saturation[2:4].sum())
    return row, a


def quiet(v):
    return np.max(np.hypot(v[:, 0], v[:, 1])) <= .01 and np.max(abs(v[:, 5])) <= .05


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def versions(baseline):
    hashes = {f"core_v01/{k}": v for k, v in scenes.versions().items()}
    hashes["core_v01/__main__.py"] = digest(Path(scenes.__file__).with_name("__main__.py"))
    hashes["core_v02/rooms.py"] = digest(Path(__file__))
    if not baseline:
        hashes["core_v02/controller.py"] = digest(Path(__file__).with_name("controller.py"))
    hashes["layouts"] = digest(scenes.ROOMS)
    return hashes


def run_one(args):
    from core_v01.controller import Controller as V01

    site, room, action, dest, baseline = args
    controller = V01() if baseline else Controller()
    row, arrays = exercise(site, room, action, controller)
    path = dest / f"{site}_{action}.npz"
    with path.open("xb") as f:
        np.savez_compressed(f, **arrays)
    row["sha256"] = digest(path)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory")
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=3)
    parser.add_argument("--site", choices=scenes.layouts(), help="default all 34")
    parser.add_argument("--action", choices=ACTIONS, help="default all 10")
    parser.add_argument("--baseline", action="store_true", help="run frozen V0.1 controller")
    args = parser.parse_args()
    rooms = scenes.layouts()
    batch = [(s, a) for s, a in cases() if (not args.site or s == args.site)
             and (not args.action or a == args.action)]
    dest = args.out
    dest.mkdir(parents=True)
    hashes = versions(args.baseline)
    manifest = dict(start_utc=datetime.now(timezone.utc).isoformat(), argv=sys.argv,
                    code=hashes, policy="core_v01" if args.baseline else "core_v02",
                    numpy=np.__version__, mujoco=mj.__version__, hardware=False,
                    controller_ms=20, integration_ms=.5, motion_commands=CASES,
                    warmup_ticks=WARMUP, sit_ticks=SIT, rise_ticks=RISE, stand_ticks=STAND,
                    brake_m=BRAKE, max_motion_ticks=MOTION, hold_ticks=HOLD,
                    sites=sorted({s for s, a in batch}), actions=sorted({a for s, a in batch}))
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    inputs = ((s, rooms[s], a, dest, args.baseline) for s, a in batch)
    rows = []
    with ProcessPoolExecutor(args.workers) as pool, (dest / "rooms.csv").open(
            "x", encoding="utf-8-sig", newline="") as csvfile:
        for row in pool.map(run_one, inputs):
            if not rows:
                writer = csv.DictWriter(csvfile, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            rows.append(row)
            if len(rows) % 10 == 0 or row["result"] != "stopped":
                print(len(rows), row["site"], row["action"], row["result"], flush=True)
                csvfile.flush()
    if versions(args.baseline) != hashes:
        raise RuntimeError("Code or geometry changed during batch")
    summary = dict(finish_utc=datetime.now(timezone.utc).isoformat(), executed=len(rows),
                   results=Counter(r["result"] for r in rows),
                   reasons=Counter(r["reason"] for r in rows),
                   frames=sum(r["steps"] for r in rows),
                   contacts=sum(r["contact"] is not None for r in rows),
                   clipped=int(sum(r["clipped_axis_steps"] for r in rows)),
                   rear_hip=int(sum(r["rear_hip_steps"] for r in rows)),
                   csv_sha256=digest(dest/"rooms.csv"))
    (dest / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)
    return 0 if summary["results"]["stopped"] == len(batch) else 1


if __name__ == "__main__":
    raise SystemExit(main())
