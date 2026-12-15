"""Build the 32-map review directly from the 4 ms branch's sealed samples."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import base64,csv,json,sys
import numpy as np
from .context import HERE
from .recover import sha,store,require,load
from .catalog import ROOT

def rows(file):
    with file.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

from .context import REGISTER
from io import BytesIO
from PIL import Image
import hashlib

def pictures(root):
    report=HERE/'K610.json'
    require(sha(report)=='0f686810c19d34b18a1c9165daa89f13e28960e80fa4a0200eecfb8a1a5fcc39','check forensic data')
    entries=load(report)['cases']
    for rec,stage in zip(entries,['waitstation','impulse','driveclock'],strict=True):
        home=root if stage=='impulse' else HERE.parents[1]/('task_p30w_s2r_'+stage)/'main'
        f,=(home/'试验/ok/K610').rglob('K610-rgb.npz')
        require(sha(f)==rec['rgb'],'wrong snapshot')
        with np.load(f,allow_pickle=False) as z:
            array=z['rgb']
            for row in rec['events']:
                pic=array[row['index']]
                require(hashlib.sha256(pic.tobytes()).hexdigest()==row['sha256'],'wrong frame')
                with BytesIO() as buf:
                    Image.fromarray(pic).save(buf,format='PNG')
                    row['image']=base64.b64encode(buf.getvalue()).decode()
    return entries

def pack(root):
    source=root/'巡检'
    for label,h in REGISTER.items():require(sha(source/label)==h,'register mismatch')
    checks=rows(source/'到站.csv')
    jobs=rows(source/'工单.csv')
    require(len(jobs)==len(set(r['shape'] for r in jobs))==32,'geometry')
    details=pictures(root)
    output=[]
    for job in jobs:
        s=job['site']
        loc=root/'试验/ok'/s
        path=loc/job['source']
        require(path.resolve().is_relative_to(loc) and sha(path)==job['trace'],'trajectory')
        entry=job
        mapfile,=loc.rglob('地图.json')
        layout=load(mapfile)[s]
        with np.load(path) as raw:
            points=raw['plant'][:,:2]
        require(len(points)*20==int(entry['end_ms']) and np.isfinite(points).all(),'positions')
        stops=[]
        for row in sorted([x for x in checks if x['site']==s],key=lambda x:x['station']):
            i=int(row['station'])
            photo=path.with_name(f'station{i}.png')
            stamps=[int(row[k]) for k in ('at_ms','decision_ms')]
            require(sha(photo)==row["photo"] and i==len(stops)+1 and row['approved']=='1' and stamps[1]-stamps[0]==1400,'station')
            stops.append(dict(when=stamps[0]/1000,image=base64.b64encode(photo.read_bytes()).decode(),
                    pos=round(float(row['receipt_mm']),2),drift=round(float(row['drift_mm']),2)))
        require(len(stops)==3,'missing station')
        # Integer ms, millimetres. Preserve the last point and the station capture instants.
        inds=sorted({*range(0,len(points),25),len(points)-1,*[int(round(p['when']*50))-1 for p in stops]})
        trace=[[int((i+1)*20),*np.rint(points[i]*1000).astype(int).tolist()] for i in inds]
        output.append(dict(site=s,title=entry['label'],mode=job['proposal'],state='COMPLETED' if job['approved']=='1' else 'REVIEW',
            review=details if s=='K610' else [],
            stops=stops,area=layout['size'],boxes=layout['boxes'],points=layout['points'],path=trace,
            home=[round(float(entry[k]),2) for k in ['home_base','home_mm','home_pressure']],challenge=layout['challenge']))
    return output

def render(root):
    payload=json.dumps(pack(root),ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    return Path(__file__).with_name('atlas.html').read_text().replace('@@PAYLOAD@@',payload)

def restore(o):
    with TemporaryDirectory() as d,patch.object(store,'ROOT',ROOT):
        dest=Path(d)
        evidence=store.materialize(o/'备份',dest,load(HERE/'锚点.json'))
        page=render(dest/ROOT)
        require(page==render(o/ROOT) and not evidence['remote_uploaded'],'viewer mismatch')
        out=HERE/'巡检地图.html'
        if out.exists():require(page==out.read_text(),'renderer changed')
        else:
            with out.open('x') as fp:fp.write(page)
        print(json.dumps(dict(viewer=sha(out),version=evidence['version'],rebuilt_from_local=True,
                    maps=32,photos=96,front_views=9,uses_local_previous_rgb=True,remote=False),ensure_ascii=False,indent=2))
if __name__=='__main__':restore(Path(sys.argv[1]))
