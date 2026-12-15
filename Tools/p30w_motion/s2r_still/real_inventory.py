"""Survey fixed capture files by original IMU clock. Never combine recording paths."""
import csv
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
from s2r_transfer import sessions as s
from .real_math import span, MS

SOURCES = {k:v[0] for k,v in s.SOURCES.items()}
SOURCES.update(pre='三圈前检_20261212T095912Z', dual='静态双摄_20261212T092827Z',
               static='静态只读_20261212T092625Z')
ROOT = s.BASE/'P30W_运动采集'


def table(path, rows):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit(job):
    key, channel, a, b = job
    root = ROOT/SOURCES[key]
    if channel == 'direct':
        root = root/'定向遥测实录'
    file = root/'session.json'
    meta = json.loads(file.read_bytes())
    s.require(meta['device'] == s.DEVICE and meta['source_kind'] == 'real' and
              meta['urdf_sha256'] == s.SHA, 'hardware')
    digest = hashlib.sha256(file.read_bytes())
    stamps, angles = [], []
    chunks = sorted((root/'raw').glob('*.jsonl.gz'))
    for index, path in enumerate(chunks, 1):
        s.require(path.name == f'{index:06}.jsonl.gz' and not path.is_symlink(), 'chunk order')
        compressed = path.read_bytes()
        digest.update(hashlib.sha256(compressed).digest())
        raw = gzip.decompress(compressed)
        marker = b'"latentos/imu"'
        offset = 0
        ts, qs = [], []
        while True:
            hit = raw.find(marker,offset)
            if hit < 0:
                break
            start = raw.rfind(b'\n',0,hit)+1
            end = raw.find(b'\n',hit)
            if end < 0:
                end = len(raw)
            _,_,topic,wire = json.loads(raw[start:end])
            s.require(topic == 'latentos/imu','topic')
            stamp, vec = s.decode('imu',bytes.fromhex(wire))
            ts.append(stamp)
            qs.append(vec[6:10])
            offset = end + 1
        if not ts:
            continue
        q = np.array(qs)
        norm = np.linalg.norm(q,axis=1)
        good = np.isfinite(norm) & (abs(norm-1)<.01)
        x,y,z,w = (q/np.where(good,norm,1)[:,None]).T
        yaw = np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
        yaw[~good] = np.nan
        stamps.append(np.array(ts,dtype=np.int64))
        angles.append(yaw)
    t = np.concatenate(stamps)
    y = np.concatenate(angles)
    peak,i,j = span(t,y)
    outer = (t < a) | (t > b) if key == 'D' else np.ones(len(t),bool)
    outside,k,l = span(t,np.where(outer,y,np.nan)) if key == 'D' else (peak,i,j)
    dt = np.diff(t)
    row = dict(source=key,channel=channel,path=str(root.relative_to(ROOT)),chunks=len(chunks),
               imu=len(t),invalid=int((~np.isfinite(y)).sum()),gaps=int((dt>10*MS).sum()),
               nonpositive=int((dt<=0).sum()),peak_deg=np.degrees(peak),start_ns=t[i],end_ns=t[j],
               outside_peak_deg=np.degrees(outside),outside_start_ns=t[k],outside_end_ns=t[l],
               data_sha=digest.hexdigest())
    print(key,channel,len(chunks),len(t),row['peak_deg'],row['outside_peak_deg'],flush=True)
    return row


def scan(folder, first, last):
    jobs = [(k,c,first,last) for k in ['C','D','A','B','pre','dual','static']
            for c in (['main','direct'] if k in 'CD' else ['main'])]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(audit,jobs))
    table(folder/'场次.csv',rows)
    return rows
