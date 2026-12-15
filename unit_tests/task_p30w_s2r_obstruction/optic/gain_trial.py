"""Optional counterfactual only. No imports to the motion or dispatch system."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from s2r_obstruction.optic import read_rgb, render
from s2r_obstruction.optic_camera import SIGNALS
from s2r_obstruction.optic_run import B, PIN, panel, pose, conditions, degrade, tally, _write

BASE = Path(__file__).resolve().parent
INDEX = B/'atlas/正式/场景.csv'
INDEX_PIN = 'b3570202f45fbe276461a4366dd487e044c4abf314687477c1b9b05624978f12'


def adjusted(rgb):
    src = read_rgb(rgb)['reading']
    if src!='unknown':
        return src,1.
    white = float(np.percentile(rgb.max(axis=2),99))
    if not 40<=white<=140:
        return src,1.
    gain = min(2.7,220/white)
    image = np.rint(np.clip(rgb*gain,0,255)).astype(np.uint8)
    return read_rgb(image)['reading'],gain


def other_maps():
    if sha256(INDEX.read_bytes()).hexdigest()!=INDEX_PIN:
        raise ValueError('index')
    seen = list(panel())
    geo,plans,*_ = PIN
    scenes,missions = json.loads(geo.read_bytes()),json.loads(plans.read_bytes())
    with INDEX.open(encoding='utf-8-sig') as handle:
        all_rows = list(csv.DictReader(handle))
    for m in sorted(all_rows,key=lambda r:r['shape']):
        if any(m[k]==n[k] for k in ('family','shape','grid_cm','site') for n,_,_ in seen):
            continue
        key = m['site']
        item = (m,scenes[key],missions[key]['normal']['result']['legs'][0])
        seen.append(item)
        yield item
        if len(seen)==60:
            return
    raise ValueError('insufficient new environment families')


def other_conditions():
    for f,l in ((0,0),(.08,0),(-.08,0),(0,.08),(0,-.08)):
        for angle in (0,7,-7):
            for signal in SIGNALS:
                yield f,l,angle,signal


def run(source,out):
    if out.exists():
        raise FileExistsError(out)
    with (source/'像素判读.csv').open(encoding='utf-8-sig') as handle:
        original = {(r['site'],int(r['case'])):r for r in csv.DictReader(handle) if r['codec']=='dim65'}
    extra = list(other_maps())
    out.mkdir(parents=True)
    freeze = dict(index=INDEX_PIN,plan=sha256((BASE/'gain_plan.md').read_bytes()).hexdigest(),
                  code=sha256(Path(__file__).read_bytes()).hexdigest(),
                  new_maps=[m for m,_,_ in extra],source=sha256((source/'像素判读.csv').read_bytes()).hexdigest())
    (out/'增益设计.json').write_text(json.dumps(freeze,ensure_ascii=False,indent=2)+'\n')
    records = []
    for batch,sites,settings in [('repeat',list(panel()),conditions),('different',extra,other_conditions)]:
        codecs = [(.38,65)] if batch=='repeat' else [(.38,65),(.50,75)]
        for meta,scene,leg in sites:
            print(batch,meta['site'],meta['family'],flush=True)
            for index,(f,l,angle,signal) in enumerate(settings()):
                cam = pose(leg,f,l,angle)
                image = render(scene,leg,cam,signal)
                expected = signal if signal in ('closed','open') and angle!=180 else 'unknown'
                for brightness,codec in codecs:
                    rgb = degrade(image,brightness,codec)
                    digest = sha256(rgb.tobytes()).hexdigest()
                    base = read_rgb(rgb)['reading']
                    if batch=='repeat':
                        old = original[(meta['site'],index)]
                        if (digest,base,expected)!=(old['sha256'],old['reading'],old['expected']):
                            raise ValueError('does not reproduce prior frame')
                    result,gain = adjusted(rgb)
                    records.append(dict(batch=batch,site=meta['site'],family=meta['family'],case=index,
                                        x=cam[0],y=cam[1],yaw=cam[2],signal=signal,
                                        brightness=brightness,jpeg_quality=codec,sha256=digest,expected=expected,
                                        baseline=base,gain=gain,reading=result))
    if len(records)!=8160:
        raise ValueError('missing records')
    _write(out/'增益对照.csv',records)
    grouped = []
    for batch,codec in [('repeat',65),('different',65),('different',75)]:
        rows = [r for r in records if r['batch']==batch and r['jpeg_quality']==codec]
        same = [dict(r,reading=r['baseline']) for r in rows]
        grouped.append(dict(batch=batch,codec=codec,baseline=tally(same),adjusted=tally(rows)))
    print(grouped)
    (out/'增益指标.json').write_text(json.dumps(grouped,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
