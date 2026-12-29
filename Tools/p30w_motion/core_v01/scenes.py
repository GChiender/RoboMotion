"""Offline MuJoCo validation in the console's 34 static inspection layouts."""
import csv
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

TESTS = Path(__file__).resolve().parents[3] / 'unit_tests'
ROOMS = TESTS / 'task_p30w_core_v01/scenes/rooms.json'
ROOMS_SHA = '7b362f6cec4e7fef117b6aa26b0fd04d9b7436a2a19769ffa54ab34895d86dac'


def layouts():
    """Frozen subset from export_rooms.py. No archive or policy loaders at runtime."""
    raw = ROOMS.read_bytes()
    if hashlib.sha256(raw).hexdigest() != ROOMS_SHA:
        raise ValueError("Unexpected benchmark inputs")
    return json.loads(raw)['rooms']


def room_xml(source, room):
    """Translate all solids by -start, preserving the robot's reset at (0, 0)."""
    root = ET.fromstring(source)
    world = root.find('worldbody')
    sx, sy = room['start']
    w, h = room['size']
    walls = [(-.1, 0, 0, h, 2.5), (w, 0, w+.1, h, 2.5),
             (0, -.1, w, 0, 2.5), (0, h, w, h+.1, 2.5)]
    for i, (x, y, u, v, z) in enumerate([*walls, *room['boxes']]):
        ET.SubElement(world, 'geom', name=f'room_{i}', type='box',
                      size=f'{(u-x)/2} {(v-y)/2} {z/2}',
                      pos=f'{(u+x)/2-sx} {(v+y)/2-sy} {z/2}',
                      group='5', contype='2', conaffinity='7', condim='3')
    return ET.tostring(root, encoding='unicode')


class Contact:
    """Latch the first room collision even if separated before the next policy tick."""
    def __init__(self, model):
        self.rooms = model.geom_group == 5
        self.hit = None
        self.time = None

    def __call__(self, model, data):
        if self.hit is None and data.ncon:
            geom = data.contact.geom
            mask = self.rooms[geom]
            if mask.any():
                self.hit = model.geom(geom[mask][0]).name
                self.time = float(data.time)


STATIC = np.array([0, 0, 0, 0, 0, 1], dtype=np.uint8)
# Match the existing atlas planning radius. The center ray alone misses K203.
OFFSETS = np.linspace(-.8, .8, 17)


def scan(model, data):
    """Ideal horizontal proximity sensor, room group only."""
    quat = data.qpos[3:7]
    w, x, y, z = quat
    yaw = math.atan2(2*(w*z+x*y), 1 - 2*(y*y+z*z))
    direction = np.array([math.cos(yaw), math.sin(yaw), 0.])
    origin = np.array([*data.qpos[:2], .20])
    side = np.array([-direction[1], direction[0], 0.])
    hit = np.empty(1, dtype=np.int32)
    # np.min propagates even a single NaN, causing a latched fault.
    return float(np.min([mj.mj_ray(model, data, origin + offset*side, direction,
                                   STATIC, 1, -1, hit) for offset in OFFSETS]))


class Brake:
    def __init__(self):
        self.stop_ms = None
        self.fault = False

    def request(self, ms, distance):
        if not math.isfinite(distance) or distance <= 0:
            self.fault = True
        if self.stop_ms is None and (self.fault or distance <= 1.):
            self.stop_ms = ms
        return [.30 if self.stop_ms is None else 0., 0., 0.]


def settled(velocities):
    """Final 25 ticks at 50 Hz. Do not infer standstill from a zero request."""
    if len(velocities) < 25:
        return False
    v = np.asarray(velocities[-25:])
    return bool(np.max(np.hypot(v[:, 0], v[:, 1])) <= .01 and np.max(abs(v[:, 5])) <= .05)


def min_clearance(room, xy):
    """Post-hoc 2-D clearance of the nominal 0.994 x 0.616 m body circle."""
    x, y = (xy + room['start']).T
    width, height = room['size']
    distance = np.minimum.reduce((x, y, width-x, height-y))
    for u, v, w, h, _ in room['boxes']:
        dx = np.maximum(0., np.maximum(u-x, x-w))
        dy = np.maximum(0., np.maximum(v-y, y-h))
        distance = np.minimum(distance, np.hypot(dx, dy))
    return float(distance.min() - math.hypot(.994, .616)/2)


def exercise(site, room, timeout_ms=55000):
    """Advance the isolated controller using only the present sensor snapshot."""
    from .world import World
    world = World(xml_transform=lambda xml: room_xml(xml, room))
    model, data = world.model, world.data
    contact = world.contact_callback = Contact(model)
    brake = Brake()
    trace = {key: [] for key in ('cmd_ms', 'range_m', 'command', 'state_ms',
                                 'pose', 'state_vel', 'tilt_deg', 'mit', 'q', 'dq', 'imu')}
    result = 'timeout'
    origin = data.qpos[:2].copy()
    for ms in range(-1000, timeout_ms + 2000, 20):
        if ms == 0:
            origin = data.qpos[:2].copy()
        if ms >= timeout_ms and brake.stop_ms is None:
            break
        distance = scan(model, data)
        cmd = [0., 0., 0.] if ms < 0 else brake.request(ms, distance)
        world.step(cmd)
        tilt = math.degrees(math.acos(np.clip(-world.gravity()[2], -1., 1.)))
        for key, value in zip(trace, (ms, distance, cmd, ms+20, data.qpos[:7].copy(),
                                     data.qvel[:6].copy(), tilt, world.mit.copy(),
                                     data.qpos[world.qi], data.qvel[world.vi],
                                     data.sensordata.copy()), strict=True):
            trace[key].append(value)
        if contact.hit or tilt > 45:
            result = 'collision' if contact.hit else 'tilt'
            break
        if brake.stop_ms is not None and ms + 20 >= brake.stop_ms + 2000:
            if brake.fault:
                result = 'sensor_fault'
            elif data.qpos[0] <= origin[0] or not any(c[0] > 0 for c in trace['command']):
                result = 'no_forward'
            elif settled(trace['state_vel']):
                result = 'stopped'
            else:
                result = 'unsettled'
            break
    arrays = {key: np.asarray(values) for key, values in trace.items()}
    xy = arrays['pose'][:, :2]
    row = dict(site=site, label=room['label'], result=result, obstacles=len(room['boxes']),
               steps=len(xy), warmup_dx_m=float(origin[0]), progress_m=float(xy[-1, 0]-origin[0]),
               lateral_peak_m=float(np.max(abs(xy[:, 1]-origin[1]))),
               tilt_peak_deg=max(trace['tilt_deg']),
               center_scan_min_m=float(arrays['range_m'].min()),
               circle_clearance_min_m=min_clearance(room, xy),
               stop_ms=brake.stop_ms, confirmed_ms=None, after_stop_peak_m=None,
               contact=contact.hit, contact_ms=None if not contact.hit else round(contact.time*1000-1000, 6))
    if result == 'stopped' and row['circle_clearance_min_m'] <= 0:
        row['result'] = 'clearance'
    if brake.stop_ms is not None:
        i = trace['cmd_ms'].index(brake.stop_ms)
        row['after_stop_peak_m'] = float(np.linalg.norm(xy[i:]-xy[i-1], axis=1).max())
        for j in range(i+24, len(xy)):
            if settled(arrays['state_vel'][j-24:j+1]):
                row['confirmed_ms'] = trace['state_ms'][j]
                break
    arrays['names'] = np.array(world.names)
    arrays['imu_ms'] = arrays['state_ms'] - model.opt.timestep*1000
    return row, arrays


def run_one(site, room, directory):
    row, arrays = exercise(site, room)
    path = directory / f'{site}.npz'
    np.savez_compressed(path, **arrays)
    row['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    return row


def versions():
    here = Path(__file__).parent
    return {name: hashlib.sha256((here/name).read_bytes()).hexdigest()
            for name in ('plant.xml', 'plant.json', 'controller.py', 'world.py', 'scenes.py')}


def main():
    import argparse
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from datetime import datetime, timezone
    import sys

    start = datetime.now(timezone.utc)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, choices=(1, 2, 3), default=2)
    parser.add_argument('--site', help='one existing room, by default all 34')
    parser.add_argument('--out', type=Path, default=TESTS/'task_p30w_core_v01/scenes' /
                        start.strftime('run_%Y%m%dT%H%M%S%fZ'))
    args = parser.parse_args()
    rooms = layouts()
    if args.site:
        if args.site not in rooms:
            parser.error('unknown site')
        rooms = {args.site: rooms[args.site]}
    args.out.mkdir(parents=True)
    info = dict(start_utc=start.isoformat(), hardware=False, step_ms=20,
                policy='core_v01.controller', sites=list(rooms), code=versions(),
                inputs={str(ROOMS.relative_to(TESTS)): ROOMS_SHA},
                mujoco=mj.__version__, numpy=np.__version__, argv=sys.argv,
                command_m_s=.3, brake_center_m=1., settle_window_ms=500,
                hold_ms=2000, lateral_ray_offsets_m=OFFSETS.tolist(),
                scope='straight approach in static map with ideal rays')
    (args.out/'manifest.json').write_text(json.dumps(info, ensure_ascii=False, indent=2)+'\n')
    rows = {}
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = {pool.submit(run_one, k, r, args.out): k for k, r in rooms.items()}
        for job in as_completed(jobs):
            key = jobs[job]
            rows[key] = job.result()
            print(key, rows[key]['result'], round(rows[key]['progress_m'], 3), flush=True)
    if versions() != info['code']:
        raise RuntimeError('Run inputs changed, cannot sign off this batch')
    with (args.out/'rooms.csv').open('x', encoding='utf-8-sig', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=next(iter(rows.values())).keys())
        writer.writeheader()
        writer.writerows(rows[k] for k in rooms)
    count = sum(r['result'] == 'stopped' for r in rows.values())
    summary = dict(finish_utc=datetime.now(timezone.utc).isoformat(), executed=len(rows),
                   stopped=count, contacts=sum(r['contact'] is not None for r in rows.values()),
                   csv_sha256=hashlib.sha256((args.out/'rooms.csv').read_bytes()).hexdigest())
    (args.out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(f"{count}/{len(rooms)} stopped · {args.out}")
    return 0 if count == len(rooms) else 1


if __name__ == '__main__':
    raise SystemExit(main())
