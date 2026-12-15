"""Build a static, offline viewer of paired diagnostic images and control samples."""
from base64 import b64decode
from binascii import Error
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import json
import math
import re

from PIL import Image

TESTS = ('空场', '单穿', '后向')
# First image from the archived W101 clear-scene pair. Encoded without resampling.
OLD_FRAME = ('iVBORw0KGgoAAAANSUhEUgAAAGAAAAA2CAIAAAC3LQuFAAAAkklEQVR4nO3SQQ2AMAAEQSBIRgAO0Ma/'
             'YlBA9tk+ZhRcNrdf97Px75g9YHUCBYGCQEGgIFAQKAgUBAoCBYGCQEGgIFAQKAgUBAoCBYGCQEGg'
             'IFAQKAgUBAoChXOMd/aGpXlQECgIFAQKAgWBgkBBoCBQECgIFAQKAgWBgkBBoCBQECgIFAQKAgWB'
             'gkBBoCBQECh8xgcEejfD44YAAAAASUVORK5CYII=')
OLD_PIXELS = 'c4978bf574d8e7095fc4d9855fe4d50907d8cf458b175bd046fba9a6ac39f356'
OLD_TABLE = '3886e0a3e0f80ebc0794244cd3a7133e5311a5326c42d53457ff255f67da0f90'
OLD_ARCHIVE = '4f78173b0b887ad491858c7dd8fd8de4ea1082349df886a44849a85fdda34bd0'


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def pair_time(front, rear):
    """Shared 10 Hz slot. In this simulation the rear imager exposes 4 ms earlier."""
    need(type(front) is int and front >= 0 and front % 100 == 0 and rear == front-4, 'pair time')
    return front, rear


def available(ready, t):
    """Ordering only; availability does not establish consumption by the controller."""
    return None if ready is None else ready <= t


def matches_previous(image):
    return image.mode == 'RGB' and image.size == (96, 54) and sha256(image.tobytes()).hexdigest() == OLD_PIXELS


def previous():
    with Image.open(BytesIO(b64decode(OLD_FRAME, validate=True))) as im:
        need(matches_previous(im), 'background changed')
    return dict(image=OLD_FRAME, pixels=OLD_PIXELS, source=OLD_ARCHIVE, scores=OLD_TABLE)


def relative(origin, pose):
    """Coordinates relative to the robot at reference exposure, with left-positive yaw."""
    if origin is None or pose is None:
        return None
    x, y, yaw = origin
    dx, dy, d = (pose[0]-x, pose[1]-y, pose[2]-yaw)
    c, s = math.cos(yaw), math.sin(yaw)
    return c*dx+s*dy, -s*dx+c*dy, math.atan2(math.sin(d), math.cos(d))


def embed(data):
    return json.dumps(data, separators=(',', ':'), ensure_ascii=False,
                      allow_nan=False, sort_keys=True).replace('<', r'\u003c')


def numeric(value):
    return type(value) in (int, float) and math.isfinite(value)


def coords(a, size):
    return isinstance(a, (list, tuple)) and len(a) == size and all(numeric(x) for x in a)


def photograph(raw, images):
    try:
        png = b64decode(raw, validate=True)
        digest = sha256(png).hexdigest()
        if digest not in images:
            with Image.open(BytesIO(png)) as im:
                need(im.format == 'PNG' and im.mode == 'RGB' and im.size == (96, 54), 'PNG format')
                im.verify()
            with Image.open(BytesIO(png)) as im:
                im.load()
            images[digest] = raw
    except (Error, OSError, SyntaxError, TypeError, ValueError) as err:
        raise ValueError('PNG required') from err
    return digest


def keyframes(r, images):
    frames, origin = [], None
    last = -1
    slots = {}
    for i, sample in enumerate(r['frames']):
        t, ready, cmd = sample['t'], sample['ready'], sample['cmd']
        need(type(t) is int and last < t <= r['end_ms'], 'frame time')
        exposure = pair_time(t, t-4)
        need(ready is None or (numeric(ready) and ready >= t), 'ready')
        need(len(sample['flags']) == 2 and all(a in (0,1,2) for a in sample['flags']), 'flags')
        need(cmd is None or coords(cmd, 3), 'command')
        need(sample['permit'] in (0,1,None), 'permit')
        need(sample['speed'] is None or (numeric(sample['speed']) and sample['speed'] >= 0), 'speed')
        pose = [sample[k] for k in ('x', 'y', 'yaw')]
        if all(v is None for v in pose):
            pose = None
        else:
            need(coords(pose, 3), 'pose')
        if i == 0:
            origin = pose
        slots[t] = sample
        seen, flags = sample.get('seen_t'), sample.get('seen_flags')
        need(seen is None or (type(seen) is int and seen <= t and seen % 100 == 0), 'future slot')
        need(flags is None or (len(flags) == 2 and all(v in (0,1,2) for v in flags)), 'observation')
        if seen in slots:
            old = slots[seen]
            need(available(old['ready'], t), 'read of pair not ready')
            need(old['flags'] == flags, 'older flags')
        shots = [photograph(sample[k], images) for k in ('front', 'rear')]
        frames.append(dict(t=t, seen_t=seen, seen_flags=flags, ready=ready, cmd=cmd, flags=sample['flags'], exposure=exposure,
                           permit=sample['permit'], speed=sample['speed'], shots=shots, pose=pose,
                           relative=relative(origin, pose), available=available(ready, t)))
        last = t
    need(0 < len(frames) <= r['pairs'], 'no frames')
    return frames


def layout(m):
    need(coords(m['size'], 2) and min(m['size']) > 0 and coords(m['start'], 2), 'map')
    need(all(coords(b, 5) or coords(b, 4) for b in m['boxes']) and
         all(coords(p, 2) for p in m['points']), 'geometry')
    return {k:m[k] for k in ('label','family','size','boxes','points','start')}


def prepare(data):
    images, sites = {}, {}
    for code, scene in sorted(data['maps'].items()):
        need(re.fullmatch('W[0-9]{3}', code), 'id')
        sites[code] = dict(layout(scene), runs={})
    for r in data['runs']:
        site, test = r['site'], r['test']
        need(site in sites and test in TESTS, 'unknown task')
        runs = sites[site]['runs']
        need(test not in runs, 'duplicate task')
        need(re.fullmatch('[0-9a-f]{64}', r['trace']), 'trace digest')
        need(r['complete'] in (0,1) and bool(r['complete']) == (r['reason'] == 'complete'), 'reason')
        need(0 <= r['signed'] <= r['steps'] and (not r['complete'] or r['signed'] == r['steps']), 'signed')
        need(coords(r['change'], 2) and all(0 <= v <= 1 for v in r['change']), 'change')
        need(coords(r['alerts'], 2) and all(0 <= a <= r['pairs'] for a in r['alerts']), 'alerts')
        need(r['path'] and all(coords(p, 2) for p in r['path']), 'path')
        need(type(r['end_ms']) is int and r['end_ms'] >= 0 and type(r['pairs']) is int, 'duration')
        packed = {k:r[k] for k in ('site','test','reason','complete','end_ms','trace','signed','steps',
                                      'pairs','change','alerts','path')}
        for k in ('old_change', 'tail_change'):
            v = r.get(k)
            need(v is None or (coords(v, 2) and all(0 <= x <= 1 for x in v)), k)
            packed[k] = v
        invalid = r.get('invalid')
        need(invalid is None or (coords(invalid, 2) and all(0 <= a <= r['pairs'] for a in invalid)), 'invalid')
        packed['invalid'] = invalid
        need(test != '后向' or packed['old_change'] is None, 'no rear baseline')
        runs[test] = dict(packed, frames=keyframes(r, images))
    need(any(m['runs'] for m in sites.values()), 'empty')
    return dict(sites=sites, images=images, tests=TESTS, previous=previous())


def render(root):
    raw = (Path(root)/'看板.json').read_bytes()
    db = prepare(json.loads(raw))
    db['source'] = sha256(raw).hexdigest()
    template = Path(__file__).with_suffix('.html').read_text(encoding='utf-8')
    need(template.count('__DATA__') == 1, 'template')
    return template.replace('__DATA__', embed(db))
