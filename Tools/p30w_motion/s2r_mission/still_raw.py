"""Verify sealed source evidence and camera bytes. Process one camera stream at a time."""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from s2r_provenance import texture_run as src
from . import still

OLD = src.DATA / '视觉/图像冻结辨识01'
TEST = src.TEST.parents[1]/'task_p30w_s2r_mission/still'
PIN = 'b6a5818c2d39a885c0446e360aabf1e44e2cd92865b8f9797e77f633b2e17c71'


def design():
    manifest = OLD/'SHA256SUMS'
    src.need(src.digest(manifest) == PIN, 'prior evidence digest')
    for item in manifest.read_text().splitlines():
        h, relative = item.split('  ',1)
        src.need(src.digest(OLD / relative) == h,'prior member digest')
    files = [Path(__file__), Path(still.__file__), Path(src.__file__), Path(src.core.__file__), TEST/'plan.md']
    return dict(inputs=PIN, code={p.name:src.digest(p) for p in files},
                camera=src.CAMS, opencv=cv2.__version__, numpy=np.__version__,
                blocks=3600, min_active=still.MIN_COACTIVE, min_amp=still.MIN_AMPLITUDE)


def records(batch):
    previous = src.read(OLD/batch/'原片基线.csv')
    fresh = src.base_info(batch)
    for r,b in zip(fresh,previous,strict=True):
        src.need(all(str(v)==b[k] for k,v in r.items() if v is not None),'raw index')
        r['status'] = b['status']
    return fresh


def observe(r, last, a, b, digest):
    stats = still.measure(a,b)
    return dict(camera=r['camera'],seq=r['seq'],band=r['band'],support=r['status'],
                board=r['board'],host=r['host'],stamp=r['stamp'],age_ms=r['age_ms'],
                prev=int(last['seq']),prev_digest=last['raw'],digest=digest,
                dt=r['board']-last['board'],dh=r['host']-last['host'],**stats)


def classify(s,thresholds):
    return still.signal(s['rate'],thresholds[s['camera']],s['dt'],s['dh'],s['host']-s['stamp'])


def read_raw(part):
    last = part[0]
    a = still.extract(src.decode(src.packet(last),False))
    out = []
    for r in part[1:]:
        b = still.extract(src.decode(src.packet(r),False))
        out.append(observe(r,last,a,b,r['raw']))
        last,a = r,b
    return out


def apply(rows,thresholds):
    for r in rows:
        r['check'] = classify(r,thresholds)


def workers():
    cv2.setNumThreads(1)
    return ProcessPoolExecutor(6)


def main(out, batch):
    plan = design()
    if batch=='D1':
        out.mkdir()
        src.dump(out/'登记.json',plan)
    else:
        src.need(json.loads((out/'登记.json').read_text())==plan, 'changed source')
    frames = records(batch)
    stride = int(os.getenv('P30_STILL_STRIDE','150'))
    src.need(stride>=1,'stride')
    jobs=[]
    for ch in src.CAMS:
        block=[x for x in frames if x['camera']==ch]
        jobs.extend(block[i:i+stride+1] for i in range(0,len(block)-1,stride))
    with workers() as pool:
        scores=[s for part in pool.map(read_raw,jobs) for s in part]
    src.need(len(scores)==len(frames)-2,'coverage')
    if batch=='D1':
        thresholds={}
        for ch in src.CAMS:
            fit=[s['rate'] for s in scores if s['camera']==ch and s['band']=='still' and s['support']=='ok']
            thresholds[ch] = still.fit(fit)
            vals=[v for v in fit if v is not None]
            print(ch,len(vals),len(fit),np.percentile(vals,[0,1,5,50,95,100]))
        src.dump(out/'阈值.json',thresholds)
    else:
        thresholds=json.loads((out/'阈值.json').read_text())
    apply(scores,thresholds)
    src.write(out/(batch+'原片.csv'),scores)
    for ch in src.CAMS:
        for band in ('still','slow','turn','unknown'):
            group = [s for s in scores if s['camera']==ch and s['band']==band]
            print(batch,ch,band,len(group),sum(x['check']=='suspicious' for x in group),sum(x['check']=='sparse' for x in group))
    print(thresholds)


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2])
