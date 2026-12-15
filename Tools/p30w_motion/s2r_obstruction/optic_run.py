"""Reproducible first-stop audit, no live cameras, motors, credentials, or external services."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import csv
import json
import math
import sys
import numpy as np
from PIL import Image

from .optic import read_rgb
from .optic_camera import render, SIGNALS
from .optic_gate import StationGate

ROOT = Path(__file__).resolve().parents[3]
U = ROOT/'unit_tests'
B = U/'task_p30w_s2r_endtour'
PIN = {
    B/'atlas/正式/几何.json':'83ca14d5296a9a4bcbcd70303c2ddedb907a89adfcc9b6806cbce592e94281ac',
    B/'atlas/正式/预案.json':'732d8330255a19dbbf4a86e53d275374dcee1e379dc983f143d1e0d56ebd2ea7',
    B/'main/三十类/布局.csv':'e7e448b8171bc3ce8afe12cee45caa3b35cc2ce8f5963cd8e7fd5eddc4a451ee',
    U/'task_p30w_s2r_scenecam/intrinsic/正式/视场.csv':'898dd0cd32ce791e133f9bc58182bf5c67e141f50f30deacca0506c00c29ba76',
    ROOT/'Tools/p30w_motion/s2r_lighting/scene.py':'6edb457fb8c5f605b0580786dcc868dd9400e2444dbf1565348d1fcc6ddf5f79',
}


def panel():
    for path,pin in PIN.items():
        if sha256(path.read_bytes()).hexdigest()!=pin:
            raise ValueError(str(path))
    maps,plans,rooms,_,_ = PIN
    raw,config = json.loads(maps.read_bytes()),json.loads(plans.read_bytes())
    with rooms.open(encoding='utf-8-sig') as handle:
        entries = list(csv.DictReader(handle))
    if len(entries)!=30 or any(len(set(e[k] for e in entries))!=30 for k in ('site','shape','family','grid_cm')):
        raise ValueError('nonunique layout panel')
    for m in entries:
        site = m['site']
        yield m,raw[site],config[site]['normal']['result']['legs'][0]


def tally(rows):
    return dict(n=len(rows),right=sum(r['reading']==r['expected'] for r in rows),
                open_count=sum(r['expected']=='open' for r in rows),
                closed_count=sum(r['expected']=='closed' for r in rows),
                wrong_open=sum(r['reading']=='open' and r['expected']!='open' for r in rows),
                wrong_closed=sum(r['reading']=='closed' and r['expected']!='closed' for r in rows),
                abstain_clear=sum(r['reading']=='unknown' and r['expected']!='unknown' for r in rows))


def pose(leg,forward=0,left=0,degrees=0):
    (a,b),(x,y) = leg[-2:]
    yaw = math.atan2(y-b,x-a)
    c,s = math.cos(yaw),math.sin(yaw)
    return x+c*forward-s*left,y+s*forward+c*left,yaw+math.radians(degrees)


def degrade(image,brightness,quality):
    buf = BytesIO()
    Image.fromarray(np.rint(image*brightness).astype(np.uint8)).save(buf,'JPEG',quality=quality,subsampling=2)
    buf.seek(0)
    with Image.open(buf) as decoded:
        return np.asarray(decoded.convert('RGB'))


def conditions():
    for forward,left in ((0,0),(0,.12),(0,-.12),(.12,0),(-.12,0)):
        for angle in (0,20,-20):
            for signal in SIGNALS:
                yield forward,left,angle,signal
    for signal in ('open','closed'):
        yield 0,0,180,signal


def frames(meta,scene,leg):
    for i,(forward,left,angle,signal) in enumerate(conditions()):
        q = pose(leg,forward,left,angle)
        image = render(scene,leg,q,signal)
        expected = signal if signal in ('open','closed') and angle!=180 else 'unknown'
        for codec,sample in (('raw',image),('jpeg70',degrade(image,1,70)),('dim65',degrade(image,.38,65))):
            result = read_rgb(sample)
            yield dict(site=meta['site'],family=meta['family'],case=i,codec=codec,
                       x=q[0],y=q[1],yaw=q[2],forward_m=forward,left_m=left,
                       offset_deg=angle,signal=signal,expected=expected,**result,
                       sha256=sha256(sample.tobytes()).hexdigest())


def episodes(meta,scene,leg):
    # Expected review times independent of detector. Input clocks are integer simulation ms.
    events = ('moving','open','open','open','occluded','closed','closed','closed',
              'missing','open','open','repeat','closed','closed','closed','late',
              'open','open','open','lost','closed','closed','partial','open','open','open')
    truth = {3:'review_open',7:'review_closed',14:'review_closed',18:'review_open',25:'review_open'}
    gate = StationGate()
    previous = None
    for i,event in enumerate(events):
        still = event!='moving'
        stamp = 100+i*100+(40 if i>=15 else 0)
        now = stamp+20
        q = pose(leg,left=.002*math.cos(i),degrees=.2*math.sin(i))
        if event=='lost':
            stamp,image = None,None
        elif event=='repeat':
            stamp,image,q = previous
        else:
            signal = event if event in SIGNALS else 'open'
            if event=='late':
                stamp = now-130
            image = render(scene,leg,q,signal)
        previous = stamp,image,q
        verdict = gate.sample(now,still,stamp,image)
        yield dict(site=meta['site'],family=meta['family'],frame=i,condition=event,x=q[0],y=q[1],yaw=q[2],
                   now_ms=now,captured_ms=stamp if stamp is not None else -1,still=int(still),
                   sha256=sha256(image.tobytes()).hexdigest() if image is not None else 'missing',
                   **read_rgb(image),**verdict,required=truth.get(i,'hold'))


def _write(path,rows):
    with path.open('x',encoding='utf-8-sig',newline='') as handle:
        writer = csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(out):
    out.mkdir(exist_ok=False,parents=True)
    inputs = dict(inherited={str(p.relative_to(ROOT)):v for p,v in PIN.items()},
                  sources={p.name:sha256(p.read_bytes()).hexdigest()
                           for p in sorted(Path(__file__).parent.glob('optic*.py'))},
                  plan=sha256((U/'task_p30w_s2r_obstruction/optic/plan.md').read_bytes()).hexdigest())
    (out/'来源.json').write_text(json.dumps(inputs,indent=2,ensure_ascii=False)+'\n')
    rows,seq = [],[]
    for meta,scene,leg in panel():
        print(meta['site'],meta['family'],flush=True)
        rows.extend(frames(meta,scene,leg))
        seq.extend(episodes(meta,scene,leg))
    if (len(rows),len(seq))!=(8280,780):
        raise ValueError('incomplete panel')
    _write(out/'像素判读.csv',rows)
    _write(out/'停靠复核.csv',seq)
    groups = []
    for key in ('site','signal','offset_deg','forward_m','left_m','expected'):
        for value in sorted({r[key] for r in rows}):
            for codec in ('raw','jpeg70','dim65'):
                part = [r for r in rows if r[key]==value and r['codec']==codec]
                groups.append(dict(axis=key,level=value,codec=codec,**tally(part)))
    _write(out/'分组.csv',groups)
    summary = dict(panel=30,nominal={},total={},timing=dict(
                  n=len(seq),right=sum(r['decision']==r['required'] for r in seq),
                  unstable_review=sum(r['decision']!='hold' and r['required']=='hold' for r in seq),
                  holds=sum(r['decision']=='hold' for r in seq),
                  open_reviews=sum(r['decision']=='review_open' for r in seq),
                  closed_reviews=sum(r['decision']=='review_closed' for r in seq)))
    for codec in ('raw','jpeg70','dim65'):
        part = [r for r in rows if r['codec']==codec]
        summary['total'][codec] = tally(part)
        summary['nominal'][codec] = tally([r for r in part if not r['forward_m'] and
                                           not r['left_m'] and not r['offset_deg']])
    print(summary)
    (out/'指标.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')


if __name__=='__main__':
    run(Path(sys.argv[1]))
