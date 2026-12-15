"""Build the 32-map review directly from the pressure branch's sealed samples."""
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

def pack(root):
    source=root/'patrol/正式'
    site={x['site']:x for x in rows(source/'逐图.csv')}
    log={x['site']:x for x in rows(source/'来源.csv') if x['arm']=='pressure'}
    checks=rows(source/'逐站.csv')
    jobs=rows(root/'调度/逐图调度.csv')
    require(len(site)==len(log)==len(jobs)==len(set(r['site'] for r in jobs))==32,'missions')
    output=[]
    for job in jobs:
        s=job['site']
        loc=root/'试验/ok'/s
        path=loc/log[s]['source']
        require(path.resolve().is_relative_to(loc) and sha(path)==job['pressure']==log[s]['trace'],'trajectory')
        entry=site[s]
        mapfile,=loc.rglob('地图.json')
        layout=load(mapfile)[s]
        with np.load(path) as raw:
            points=raw['plant'][:,:2]
        require(len(points)*20==int(entry['end_ms_5_5']) and np.isfinite(points).all(),'positions')
        stops=[]
        for row in sorted([x for x in checks if x['site']==s],key=lambda x:x['station']):
            i=int(row['station'])
            photo=path.with_name(f'station{i}.png')
            stamps=[int(row[k+'_5_5']) for k in ('at_ms','decision_ms')]
            require(i==len(stops)+1 and row['approved_5_5']=='1' and stamps[1]-stamps[0]==1400,'station')
            stops.append(dict(when=stamps[0]/1000,image=base64.b64encode(photo.read_bytes()).decode(),
                    pos=round(float(row['receipt_mm_5_5']),2),drift=round(float(row['drift_mm_5_5']),2)))
        require(len(stops)==3,'missing station')
        # Integer ms, millimetres. Preserve the last point and the station capture instants.
        inds=sorted({*range(0,len(points),25),len(points)-1,*[int(round(p['when']*50))-1 for p in stops]})
        trace=[[int((i+1)*20),*np.rint(points[i]*1000).astype(int).tolist()] for i in inds]
        output.append(dict(site=s,title=entry['label'],mode=job['mode'],state=job['state'],
            stops=stops,area=layout['size'],boxes=layout['boxes'],points=layout['points'],path=trace,
            home=[round(float(entry['home_mm_'+k]),2) for k in ['0','5_5']],challenge=layout['challenge']))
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
                    maps=32,photos=96,remote=False),ensure_ascii=False,indent=2))
if __name__=='__main__':restore(Path(sys.argv[1]))
