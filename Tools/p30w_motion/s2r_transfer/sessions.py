"""Read locked local P30W captures. Preserve wire order and native clocks, never fill gaps."""
import gzip
import hashlib
import json
import struct
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

MS = 1_000_000
PAD = 2000 * MS
BASE = (Path.home() / 'Workspace/RoboDog/实验')
DEVICE = 'P30W-C0-HW0D3'
URDF = BASE / 'P30W_can3_相机_20261210T055907Z/主板文件/share/latentos_assets/robot/P30W/C0/HW0D3/p30w_c0_hw0d3.urdf'
SHA = '9806f99efa7ed5eb1b167761ef654482e6a731e8eacafa6d59b3c80cf23a07a6'

# Zero denotes session.json. Positive keys denote the original raw chunk number.
SOURCES = {
    'A': ('步控_20261211T092739_087264209Z', '30296c7b8cda44bfb0418b586a2fd281', {
        0: '9dca578263939c5de9ec357e282534305ad117a0503432f839fd85951c2dfc1e',
        68: 'ee08989cca94881d4a61c46e3c8a543dbc8a01bf855201ff10fb8db91d7ba099',
        69: '2214d481fd30031305eeab9d56542d1604ba6b7cc7fcf35570a5bb4e61f62ee4'}),
    'B': ('步控_20261212T020144_818778464Z', '9568ad8d6962449f965d3e1b2a1836e9', {
        0: '136f164be9b25058a44c32ebbd3fa5a22eadfef60e2f5f0e60baef5677c7187f',
        6: '1fef73ff4d3c5ba18bc6929fcc170ca57ad1b4b3cbaa94aa2921ddbc76c7fed1'}),
    'C': ('步控_20261212T022002_376950376Z', '2de55b108fce4a01a1c92836c11f00aa', {
        0: '32edd317eb9af18650361b3de58d3558813e6bc700c93ecc9a27ccef50198e4d',
        78: 'ac0e8b45d71d3af644ca79936493ba2d654f03edfbe3c4af20678e155390ce43',
        79: '7b04622dec2a7567a64184e69cd1cdce85742f104aad1eafb62a727f0c360e42',
        184: '5f7049a5820945df7cdc3c143d73e48b2688260491b6b03d7a23db27add79bba',
        185: '97794e5225700e767e896ad3be8f233c3bb43ed103e8f8ad9154948c11d07ab5'}),
    'D': ('手动双向三圈_20261212T100859Z', '53db074df5474674804aa45eaf3fbfb1', {
        0: 'f8e88a1d3a2c7de833ee17820a6b5726425e2b16dd4f9a61905beb8705b89be7',
        27: 'ebdb02a670cd70a563cefbcc520f7a027bb975c5d9091071379b2b633531c3f4'}),
}
CASES = {
    'A0': (1796983148899783911, 1796983166033787169, [68,69]),
    'B6': (1797041129528740716, 1797041136296737677, [6]),
    'C79': (1797043492479191259, 1797043499247186179, [78,79]),
    'C184': (1797045615778533605, 1797045622544528567, [184,185]),
    'D27': (1797070612803494755, 1797070619595497341, [27]),
}
TOPICS = {
    'latentos/joint_command_mit': 'target',
    'latentos/joint_state': 'state',
    'latentos/imu': 'imu',
    'latentos/mc/se2_velocity_command': 'cmd'
}
FIELDS = {
    'target': 'position velocity effort stiffness damping max_effort heart',
    'state': 'position velocity effort motor_temp pcb_temp state_num err_num heart',
    'imu': 'ax ay az wx wy wz qx qy qz qw',
    'cmd': 'x y yaw'
}
SCHEMA = {'target': 0xaad60186e8dfb393, 'state': 0x04ce1c56c31cad3a,
          'imu': 0x0a7fd2381b9a3715, 'cmd': 0xa5a0714c5ad2f368}
NAMES = [f'{leg}_{part}_joint' for leg in ('FL','RL','FR','RR')
         for part in ('hip','thigh','calf','foot')]
LEGS = np.arange(16) % 4 != 3
LIMIT = {'state':4, 'target':4, 'imu':10}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def match(name, z):
    expected = dict(capture_id=SOURCES[name[0]][1], device=DEVICE, urdf_sha256=SHA, source_kind='real')
    return all(z.get(k) == v for k,v in expected.items())


@lru_cache(maxsize=8)
def order(data):
    names = []
    off = 0
    for i in range(16):
        size, = struct.unpack_from('<I', data, off)
        names.append(data[off+4:off+4+size].decode('ascii'))
        off += size+4
    require(off == len(data) and set(names) == set(NAMES), 'joint labels')
    return [names.index(n) for n in NAMES]


def decode(k, data):
    *hdr, t = struct.unpack_from('<4sBBHQbq', data)
    require(hdr == [b'LOCD',1,0,0,SCHEMA[k],1] and t > 0, 'wire header')
    if k == 'imu':
        u = struct.unpack('<bq3dbq3dbq4d', data[25:])
        require(all(u[i:i+2] == (1,t) for i in (0,5,10)), 'mixed IMU clocks')
        return t, u[2:5]+u[7:10]+u[12:]
    if k == 'cmd':
        return t, struct.unpack('<3d',data[25:])
    require(data[25] == 16, 'joint count')
    mat = struct.unpack('<96d16h' if k == 'target' else '<48d80h', data[298:])
    return t, np.asarray(mat,dtype='<f8').reshape(-1,16).T[order(data[26:298])]


def gaps(k, t, h):
    db, dh = np.diff(t), np.diff(h)
    idx = np.flatnonzero((db <= 0) | (db > LIMIT[k]*MS) | (dh < 0) | (dh > 20*MS))
    return [dict(before=int(t[i]), after=int(t[i+1]), board_ns=int(db[i]),
                 host_ns=int(dh[i])) for i in idx]


def extract(name):
    src, capture_id, locked = SOURCES[name[0]]
    start, end, chunks = CASES[name]
    directory = BASE/'P30W_运动采集'/src
    source = {n:directory/(f'raw/{n:06}.jsonl.gz' if n else 'session.json') for n in [0]+chunks}
    require(sha(URDF) == SHA and all(sha(p)==locked[n] for n,p in source.items()), 'source hash')
    require(match(name, json.loads(source[0].read_bytes())), 'source identity')
    samples = {k:[] for k in FIELDS}
    target_hash = hashlib.sha256()
    action_hash = hashlib.sha256()
    for n in chunks:
        with gzip.open(source[n]) as stream:
            for line_no, line in enumerate(stream,1):
                wall,host,topic,payload = json.loads(line)
                if topic not in TOPICS:
                    continue
                k = TOPICS[topic]
                wire = bytes.fromhex(payload)
                stamp, = struct.unpack_from('<q',wire,17)
                if not start-PAD <= stamp < end+PAD:
                    continue
                t, sample = decode(k,wire)
                samples[k].append((t,host,wall,n,line_no,sample))
                if k == 'target':
                    target_hash.update(wire)
                    if start <= t < end:
                        action_hash.update(wire)
    details = dict(session=src, capture_id=capture_id, start_ns=start, end_ns=end,
                   source_sha256={str(p.relative_to(directory)):locked[n] for n,p in source.items()},
                   target_wire_sha256=target_hash.hexdigest(),
                   action_target_wire_sha256=action_hash.hexdigest())
    data = dict(joint_names=np.array(NAMES),start_ns=np.int64(start),end_ns=np.int64(end))
    for k, rows in samples.items():
        require(len(rows)>2, 'missing '+k)
        t, host, wall, chunk, line, mat = zip(*rows)
        for key, values in (('board_ns',t),('host_mono_ns',host),('host_ns',host),
                            ('host_unix_ns',wall),('chunk',chunk),('line',line)):
            data[k+'_'+key] = np.asarray(values,dtype='<i8')
        data[k+'_fields'] = np.array(FIELDS[k].split())
        data[k] = np.asarray(mat,dtype='<f8')
        require(np.isfinite(data[k]).all(), 'nonfinite '+k)
    require(np.all(np.diff(data['target_board_ns'])>0), 'target order')
    t = data['target_board_ns']
    i,j = np.searchsorted(t,[start,end])
    require(0<i<j<len(t) and t[i]==start and t[j]==end, 'target edges')
    leg = data['target'][:,LEGS,:]
    require((leg[i:j,:,3]==500).all() and (leg[j,:,3]==0).all(), 'unload')
    if name == 'C79':
        stand = np.tile([0,.8,-1.5],4)
        require(np.allclose(leg[i-1,:,0],stand,atol=1e-9,rtol=0) and
                not np.allclose(leg[i,:,0],stand,atol=1e-9,rtol=0),'sit boundary')
    else:
        require((leg[i-1,:,3]==(0 if name=='A0' else 80)).all(), 'preceding profile')
    details['target_float64_sha256'] = hashlib.sha256(data['target'].tobytes()).hexdigest()
    return data, details


def audit(d, lo, hi):
    """Half-open board window. A later host gap does not contaminate its prefix."""
    out = {'streams': {}}
    views = {}
    for k,limit in LIMIT.items():
        t = d[k+'_board_ns']
        h = d[k+'_host_mono_ns']
        mask = (t>=lo)&(t<hi)
        t, h, views[k] = t[mask], h[mask], d[k][mask]
        require(len(t)>2, 'empty '+k)
        out['streams'][k] = dict(n=len(t), first_ns=int(t[0]), last_ns=int(t[-1]),
            max_board_ms=float(np.diff(t).max()/MS), max_host_ms=float(np.diff(h).max()/MS),
            boundary_ok=bool(0<=t[0]-lo<=limit*MS and 0<hi-t[-1]<=limit*MS),
            gaps=gaps(k,t,h))
    st, cmd, imu = (views[k] for k in ('state','target','imu'))
    heart = cmd[:,:,6]
    out['bad_heart_rows'] = int(np.count_nonzero(np.any((heart!=heart[:,:1])|(heart<0)|(heart>=200),axis=1)))
    out['bad_heart_steps'] = int(np.count_nonzero(np.diff(heart[:,0])%200 != 1))
    out['bad_state_rows'] = int(np.count_nonzero(np.any((st[:,:,5]!=4096)|(st[:,:,6]!=0),axis=1)))
    out['quaternion_error_max'] = float(np.abs(np.linalg.norm(imu[:,6:],axis=1)-1).max())
    t = d['imu_board_ns']
    t = t[(t>=lo)&(t<hi)]
    edges = np.r_[0,1+np.flatnonzero(np.any(np.diff(imu[:,:6],axis=0)!=0,axis=1))]
    out['same_imu_ms_max'] = float((t[np.r_[edges[1:],len(t)]-1]-t[edges]).max()/MS)
    out['ok'] = (all(not z['gaps'] and z['boundary_ok'] for z in out['streams'].values())
        and out['quaternion_error_max']<.02 and out['same_imu_ms_max']<100
        and not (out['bad_heart_steps'] or out['bad_heart_rows'] or out['bad_state_rows']))
    return out


def export(destination):
    dest = Path(destination)
    dest.mkdir(parents=True,exist_ok=False)
    results = {}
    for name in CASES:
        data, meta = extract(name)
        start, end = meta['start_ns'], meta['end_ns']
        meta['full'] = audit(data,start-PAD,end+PAD)
        meta['replay'] = audit(data,start-40*MS,end+300*MS)
        meta['action'] = audit(data,start,end)
        meta['se2_peak_abs'] = np.max(np.abs(data['cmd']),axis=0).tolist()
        require(meta['replay']['ok'], 'invalid replay '+name)
        path = dest/(name+'.npz')
        with path.open('xb') as f:
            np.savez_compressed(f,**data)
        with np.load(path,allow_pickle=False) as back:
            require(set(back.files)==set(data) and all(np.array_equal(back[k],v) for k,v in data.items()),
                    'npz readback')
        meta['sha256'] = sha(path)
        results[name] = meta
        print(name,meta['sha256'],meta['full']['ok'],meta['replay']['ok'],flush=True)
    out = dict(device=DEVICE, urdf=str(URDF.relative_to(BASE)), urdf_sha256=SHA, cases=results,
               program_sha256=sha(Path(__file__)), numpy=np.__version__, python=sys.version.split()[0])
    with (dest/'sessions.json').open('x') as f:
        json.dump(out,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    export(sys.argv[1])
