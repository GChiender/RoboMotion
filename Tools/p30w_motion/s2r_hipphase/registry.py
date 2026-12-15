"""Merged, source-linked map register. Keep usage categories separate."""
from .source import *
from .patrol import src
from hashlib import sha256
import json
def rows():
    legacy=json.loads((src.MAPS/'几何.json').read_text())
    extension=json.loads((HERE/'新场评估/地图.json').read_text())
    jobs=read(HERE/'评估/工单.csv')+read(HERE/'新场评估/工单.csv')
    require(not set(legacy)&set(extension),'site ID')
    result=[]
    for new,records in [(False,read(src.MAPS/'场景.csv')),(True,[v['record'] for v in extension.values()])]:
        for r in records:
            site=r['site']
            geometry=extension[site]['shape'] if new else legacy[site]
            floor=json.dumps([geometry['size'],sorted(box[:4] for box in geometry['boxes'])],separators=(',',':'))
            active=[j for j in jobs if j['site']==site]
            result.append(dict(site=site,source='H70' if new else 'atlas',label=r['label'],family=r['family'],
              width_m=geometry['size'][0],height_m=geometry['size'][1],boxes=len(geometry['boxes']),
              floor_sha256=sha256(floor.encode()).hexdigest(),tested_here=len(active),completed=sum(j['outcome']=='complete' for j in active),
              file=str(HERE/'新场评估/地图.json' if new else src.MAPS/'几何.json')))
    require(len(result)==566 and sum(r['tested_here'] for r in result)==272,'missing site')
    return result
if __name__=='__main__':
    import tempfile
    f=HERE/'环境索引.csv'
    with tempfile.TemporaryDirectory() as temp:
        target=Path(temp)/f.name
        rr=rows()
        dump(target,rr)
        if not f.exists():
            with f.open('xb') as fd:fd.write(target.read_bytes())
        require(sha(f)==sha(target),'map changes')
        print(len(rr),len(set(r['floor_sha256'] for r in rr)),sum(bool(r['tested_here']) for r in rr))
