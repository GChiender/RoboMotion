"""Build a portable, geometry-only P30W atlas from the verified map inventory."""
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

from s2r_recovery.layouts import footprint

ROOT = Path(__file__).resolve().parents[3]
TEST = ROOT / 'unit_tests'
OLD_LIST = TEST / 'task_p30w_s2r_passage/main/list.log'
OLD_GEOMETRY = TEST / 'task_p30w_s2r_refuge/fleet/整批/设计.json'
NEW = TEST / 'task_p30w_s2r_sweep/main/地图'
FIELDS = ('site','label','family','grid_cm','source')
SOURCE = '视觉/起点与转向01/地图/地图.json'
MODES = ('standard','buffer')
BANDS = {'standard':[4.2,3.4,5.,7.8], 'buffer':[3.,2.,6.2,9.2]}
EXPECTED = {'S'+str(n) for n in range(601,633)}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def group(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['site'],row['route']].append(row)
    require(set(grouped)=={(s,m) for s in EXPECTED for m in MODES}, 'unexpected or incomplete plans')
    return grouped


def assemble(rows, scene, header, mode):
    site = scene['id']
    legs = [[] for _ in range(4)]
    lengths = [0.]*4
    prev = scene['start']
    clearance = float('inf')
    cursor = 0
    for k, row in enumerate(rows):
        leg = int(row['leg'])
        require(0<=leg<=3 and cursor<=leg<=cursor+1 and int(row['step'])==k and
                row['site']==site and row['route']==mode, site+' sequence')
        cursor = leg
        a,b = ([float(row['x'+j]),float(row['y'+j])] for j in ['0','1'])
        require(math.dist(a,prev)<=1.e-8 and all(0<=v<=limit for v,limit in zip(b,scene['size'])),
                site+' continuity')
        length = math.dist(a,b)
        require(0<length<=2.60000001 and abs(length-float(row['length_m']))<=1.e-8,
                site+' segment length')
        require(float(row['clearance_m'])>=.8-1.e-8, site+' plan clearance')
        clearance = min(clearance,float(row['clearance_m']))
        lengths[leg] += length
        if not legs[leg]:
            legs[leg].append(a)
        legs[leg].append(b)
        prev = b
    for leg, target in zip(legs,[*scene['points'],scene['start']],strict=True):
        require(len(leg)>1 and math.dist(leg[-1],target)<1.e-8,site+' station order')
    require(legs[-1][-2:]==[[.8,5.6],[1.8,5.6]],site+' home heading')
    require(abs(sum(lengths)-float(header[mode+'_m']))<1.e-8 and
            len(rows)+3==int(header[mode+'_tasks']),site+' plan totals')
    return dict(legs=legs, length=sum(lengths), parts=lengths, clearance=clearance,
                segments=len(rows), band=BANDS[mode])


def collect():
    old = read(OLD_LIST)
    metadata = read(NEW/'布局.csv')
    scenes = json.loads(OLD_GEOMETRY.read_text())['maps']
    new = json.loads((NEW/'地图.json').read_text())
    grouped = group(read(NEW/'分段.csv'))
    require(len(old)==len(scenes)==256 and {r['site'] for r in old}==set(scenes), 'old sites')
    require(len(metadata)==32 and set(new)=={r['site'] for r in metadata}==EXPECTED, 'new sites')
    require(not set(scenes)&set(new), 'duplicate site')
    records = []
    for r in old+metadata:
        site = r['site']
        scene = new[site] if site in new else scenes[site]
        require(site==scene['id'] and all(r[k]==scene[k] for k in ('label','family')) and
                footprint(scene)==r['grid_cm'] and len(scene['points'])==3, site+' identity')
        geometry = {k:scene[k] for k in ('size','boxes','points','start')}
        paths = {}
        if site in new:
            require(r['wall']==scene['hash'] and scene['start']==[1.8,5.6] and
                    scene['size']==[14.,11.2],site+' dimensions')
            paths = {m:assemble(grouped[site,m],scene,r,m) for m in MODES}
        row = {k:r[k] for k in FIELDS[:-1]}
        row['source'] = SOURCE if paths else r['source']
        records.append(dict(**row,**geometry,routes=paths))
    require(len({r['grid_cm'] for r in records})==288, 'duplicate geometry')
    return records


def render(data):
    serialized = json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    template = Path(__file__).with_name('atlas.html').read_text()
    require(template.count('__SCENES__')==1, 'template')
    return template.replace('__SCENES__',serialized.replace('<',r'\u003c'))


def build(dest):
    dest.mkdir(parents=True,exist_ok=True)
    records = collect()
    with (dest/'目录.csv').open('x',encoding='utf-8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=FIELDS,extrasaction='ignore',lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
    with (dest/'巡检布局.html').open('x',encoding='utf-8') as f:
        f.write(render(records))
    with (dest/'输入.sha256').open('x',encoding='utf-8') as f:
        for p in (OLD_LIST,OLD_GEOMETRY,NEW/'地图.json',NEW/'布局.csv',NEW/'分段.csv'):
            print(hashlib.sha256(p.read_bytes()).hexdigest(),p.relative_to(ROOT),sep='  ',file=f)
    print('布局',len(records),'两组计划',sum(bool(r['routes']) for r in records))


if __name__=='__main__':
    build(Path(sys.argv[1]))
