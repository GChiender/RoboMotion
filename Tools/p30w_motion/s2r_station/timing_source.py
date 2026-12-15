"""Read-only P30W-C0-HW0D3 historical sources; no control or sensor APIs."""
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from s2r_transfer.sessions import (BASE, SOURCES, TOPICS, LIMIT, NAMES, decode, match,
                                   require, sha, MS)
from s2r_lighting.motion_run import data, SOURCE, PINS, PAD

C = BASE / 'P30W_运动采集' / SOURCES['C'][0]
LABELS = ([f'左横移_00{n}' for n in range(2, 6)] + [f'右横移_00{n}' for n in range(1, 4)] +
          ['前进_001', '后退_001', '原地左旋_001', '原地右旋_001'])
LIMITS = {**LIMIT, 'cmd': 50, 'pad': 61}


def matrix(rows):
    if not rows:
        return np.array([], dtype='i8'), np.array([], dtype='i8'), np.empty((0, 3))
    return tuple(np.asarray(v) for v in zip(*rows))


def read_c(pins):
    """Read only the C packet shards spanning the action folders."""
    def pin(p):
        pins[str(p.relative_to(BASE))] = sha(p)
        return p

    session = pin(C/'session.json')
    require(sha(session) == SOURCES['C'][2][0] and match('C', json.loads(session.read_text())), 'C identity')
    commands = []
    fingerprints = set()
    for n in range(159, 186):
        with gzip.open(pin(C/'raw'/f'{n:06d}.jsonl.gz')) as f:
            for line in f:
                if b'latentos/mc/se2_velocity_command' in line:
                    _, h, topic, wire = json.loads(line)
                    require(TOPICS[topic] == 'cmd', 'SE2')
                    t, u = decode('cmd', bytes.fromhex(wire))
                    commands.append((t,h,u))
                else:
                    wire = line.split(b'"',4)[3]
                    fingerprints.add(sha256(wire).digest())
    master = matrix(commands)
    require(np.all(np.diff(master[0]) > 0), 'cmd order')
    for label in LABELS:
        d = C/'分动作数据'/label
        meta = json.loads(pin(d/'manifest.json').read_text())
        notes = [json.loads(x) for x in pin(d/'缺口.jsonl').read_text().splitlines()]
        require(meta['name'] == label and meta['session'] == str(C)
                and meta['telemetry_source'] == str(C/'定向遥测实录')
                and meta['time_basis'] == 'host_monotonic_ns_[start,end)'
                and Counter(x['kind'] for x in notes) == meta['issues'], 'manifest')
        streams = {k:[] for k in LIMIT}
        unmatched = Counter()
        with gzip.open(pin(d/'raw.jsonl.gz')) as f:
            for line in f:
                _, h, topic, wire = json.loads(line)
                key = TOPICS[topic]
                if sha256(wire.encode('ascii')).digest() not in fingerprints:
                    unmatched[key] += 1
                t, v = decode(key, bytes.fromhex(wire))
                require(meta['start_ns'] <= h < meta['end_ns'], 'C host')
                streams[key].append((t,h,v))
        require(all(len(streams[TOPICS[k]]) == n for k,n in meta['telemetry_counts'].items()), 'totals')
        streams = {k:matrix(v) for k,v in streams.items()}
        first, last = max(v[0][0] for v in streams.values()), min(v[0][-1] for v in streams.values())
        require(master[0][0] < first <= last < master[0][-1], 'C coverage')
        i,j = master[0].searchsorted([first,last+1])
        streams['cmd'] = tuple(v[i:j] for v in master)
        require(not streams['state'][2][:,:,6].any(), 'C joint error')
        t,h,state = streams['state']
        streams['state'] = (t,h,state[:,:,1])
        with gzip.open(pin(d/'逐帧IMU.jsonl.gz')) as f:
            frames = [json.loads(line) for line in f]
        cameras = {}
        for cam, count in meta['frame_counts'].items():
            rows = [r for r in frames if r['camera'] == cam]
            require(len(rows) == count, 'C frame count')
            cameras[cam] = (np.array([r['board_unix_ns'] for r in rows],dtype='i8'),
                            np.array([r['board_nearest_imu_ns'] or 0 for r in rows],dtype='i8'))
        meta['unmatched'] = dict(unmatched)
        yield label, streams, cameras, meta


def read_d(pins):
    _, frames, times, raw = data()
    for p,h in PINS.items():
        pins[str(p.relative_to(BASE)) if p.is_relative_to(BASE) else str(p.relative_to(Path(__file__).resolve().parents[3]))] = h
    hosts = {'pad':np.array([json.loads(b)['ns'] for b in PAD.read_text().splitlines()])}
    with np.load(SOURCE) as z:
        for key in ('state','imu','target','cmd'):
            hosts[key] = z['mono_ns' if key == 'state' else 'raw_'+key+'_mono_ns']
    streams = {k:(times[k],hosts[k],raw[k]) for k in times}
    cameras = {}
    for cam in ('video0','video2'):
        rows = [r for r in frames if r['camera'] == cam]
        cameras[cam] = (np.array([r['board_ns'] for r in rows]), None)
    return 'D', streams, cameras, dict(status='historical',issues={})


def check(streams):
    for key,(t,h,v) in streams.items():
        require(len(t)==len(h)==len(v) and np.isfinite(v).all() and
                np.all(np.diff(t)>0) and np.all(np.diff(h)>=0), key+' clock')
    require(streams['state'][2].shape[1:] == (len(NAMES),)
            and streams['target'][2].shape[1:] == (16,7), 'axes')
