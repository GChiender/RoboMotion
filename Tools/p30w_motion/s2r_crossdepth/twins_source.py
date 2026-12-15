"""Verify original D metadata, both JPEG streams and raw IMU packets in place."""
from pathlib import Path
import csv, gzip, hashlib, json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
from s2r_rgb.inputs import LIVE_RECORD as RAW, CAM
from s2r_transfer.sessions import decode
from s2r_lighting.real_eval import reduce_bgr
from s2r_scenecam.edge_eval import diagnose
from s2r_newaisle.texture import hints
from .twins import MS, require, persistent

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
OLD = Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_lighting/real/正式/原帧.csv'
ROOT = RAW.parents[1]
ORGANIZED = ROOT/'P30W_动作整理'/RAW.name
FULL = ROOT/'P30W_仿真训练'/RAW.name/'备份/全场母源.npz'
INDEX = ORGANIZED/'原始文件.sha256'
CUT = ORGANIZED/'主操作段_原频率.npz'
PINS = {INDEX:'aa0ff3af66ee93fd07a69cd19cb79a4255336306ae1c8a901964a8a641f9211c',
        FULL:'fe7e07b83c778f34dc595aca6110cf9f634051732aecec8b56cf3f40cf7e87f3',
        CUT:'3978e0e4ef2d33b19a8e32d244b78d5cfaa6a63dd1c67488b0e8f7a3b0753dcc',
        OLD:'7119d185a5ed2c4d9ae7b1b9ce93943cced3e69d3a03cf699144aaeba5255ef2'}


def digest(p):
    require(p.is_file() and p.resolve() == p, 'changed path')
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def checked(path, hashes):
    require(digest(path) == hashes[str(path.relative_to(RAW))], 'source hash')
    return path


def imu(hashes):
    clock = []
    values = []
    for n in range(1,28):
        with gzip.open(checked(RAW/'raw'/f'{n:06d}.jsonl.gz', hashes),'rb') as f:
            for line in f:
                if b'"latentos/imu"' not in line:
                    continue
                _,_,topic,encoded = json.loads(line)
                require(topic == 'latentos/imu','topic')
                stamp, packet = decode('imu',bytes.fromhex(encoded))
                clock.append(stamp)
                values.append(packet)
    t, raw = np.array(clock,dtype=np.int64), np.asarray(values)
    with np.load(FULL,allow_pickle=False) as z:
        require(len(t) == 107231 and np.all(np.diff(t)>0) and
                np.array_equal(t,z['raw_imu_send_ns']) and np.array_equal(raw,z['raw_imu']), 'raw IMU')
    with np.load(CUT,allow_pickle=False) as z:
        intervals = z['turn_command_board_ns'].tolist()
    require(len(intervals)==4 and all(v[1]<w[0] for v,w in zip(intervals,intervals[1:])), 'actions')
    return t,raw[:,3:6],[('D'+str(i+7),a,b) for i,(a,b) in enumerate(intervals)]


def camera(cam, hashes, prior):
    source = RAW/'同步影像'/cam
    frames = []
    seen = set()
    last = None
    for number in range(1,10):
        path = source/f'{number:07d}'
        with checked(path.with_suffix('.jsonl'),hashes).open() as f:
            records = [json.loads(line) for line in f]
        with checked(path.with_suffix('.mjpg'),hashes).open('rb') as f:
            for j,r in enumerate(records):
                s, stamp, driver = r['sequence'],r['board_unix_ns'],r['v4l2_mono_ns']
                require(r['epoch']==1 and r['jpeg_markers'] and stamp==driver+r['clock_offset_ns'] and
                        r['board_dequeue_mono_ns']>=driver and f.tell()==r['offset_bytes'], 'metadata')
                blob = f.read(r['length_bytes'])
                require(len(blob)==r['length_bytes'] and blob[:2]==b'\xff\xd8' and blob[-2:]==b'\xff\xd9','JPEG')
                digest_jpeg = hashlib.sha256(blob).hexdigest()
                bgr = cv2.imdecode(np.frombuffer(blob,np.uint8),cv2.IMREAD_COLOR)
                rgb = reduce_bgr(bgr)
                digest_rgb = hashlib.sha256(rgb).hexdigest()
                d = diagnose(rgb)
                if s in prior:
                    v=prior[s]
                    require((int(v['board_ns']),v['sha256'],v['rgb_sha256'],v['reason'],int(v['vote']))==
                            (stamp,digest_jpeg,digest_rgb,d['reason'],d['vote']), 'prior frame')
                    seen.add(s)
                rec = dict(seq=s, part=number, idx=j, stamp=stamp, boot=r['boot_id'], driver=driver,
                           dq=r['board_dequeue_mono_ns'],rx=r['host_rx_mono_ns'],vote=d['vote'],
                           reason=d['reason'],jpeg=digest_jpeg,rgb=digest_rgb,uncertainty=r['clock_uncertainty_ns'])
                if last is not None:
                    delta=np.abs(rgb.astype(np.int16)-last[0])
                    rec.update(identical=bool(np.array_equal(last[1],bgr)),mad=float(delta.mean()),
                               changed=delta.any(axis=(0,2)))
                frames.append(rec)
                last=rgb,bgr
            require(not f.read(1), 'unindexed bytes')
    require(len(frames)==5301 and seen == set(prior), 'frame coverage')
    seq = [r['seq'] for r in frames]
    clock = [r['stamp'] for r in frames]
    valid=(np.diff(seq)==1)&(np.diff(clock)>0)&(np.diff(clock)<=150*MS)
    changed=np.asarray([r.pop('changed') for r in frames[1:]])
    edge=(hints(~changed[:,:12].any(1)&valid,changed[:,12:84].any(1))|
          hints(~changed[:,84:].any(1)&valid,changed[:,12:84].any(1)))
    stale=persistent(seq,clock,[r['identical'] for r in frames[1:]])
    for f,v,z in zip(frames,edge,stale,strict=True):
        f.update(strip=bool(v),frozen=z)
    print('checked',cam,len(frames),len(seen),flush=True)
    return frames


def acquire():
    require(all(digest(f)==v for f,v in PINS.items()), 'source drift')
    with INDEX.open() as f:
        hashes={p:h for h,p in (line.rstrip('\n').split('  ./',1) for line in f)}
    with OLD.open(encoding='utf-8-sig') as f:
        old=[r for r in csv.DictReader(f) if r['event'].startswith('D')]
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(camera,cam,hashes,{int(r['seq']):r for r in old if r['camera']==cam}) for cam in CAM]
        inertial=imu(hashes)
        pair=[j.result() for j in jobs]
    require(len({r['boot'] for rows in pair for r in rows})==1,'multiple boot clocks')
    return pair,inertial
