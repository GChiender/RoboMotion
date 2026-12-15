"""Frozen dual-camera static branch probes on an immutable stratified sample."""
from pathlib import Path
import json,sys
from unittest.mock import patch
from s2r_arrival.long_source import SOURCE,VISION,camera,digest,require
from .alarm_content import evidence
ROOT=VISION/'停车航向01/long'
def read(path):
    return [json.loads(r) for r in path.open()]

def choose(rows):
    require(len(rows)==6400,'size')
    return sorted(set(range(100,6400,200))|{i for i,r in enumerate(rows) if any(v['full']['near'] for v in r['views'])})

def run(dest):
    camera.offline()
    gpu=read(ROOT/'replay/gpu.jsonl')
    pairs=read(ROOT/'replay/pairs.jsonl')
    net,warm,meta=camera.setup(VISION)
    print('setup ready',flush=True)
    net.fresh()
    for pair in warm:net.eval(pair)
    net.fresh()
    fn=net.lane.one
    table=[]
    def inspect(frame,pred,*args,**kw):
        row=fn(frame,pred,*args,**kw)
        im,c,t,boot=frame
        box=row['tuned']['scene']['bbox_xyxy']
        region=row['mask'][30:39,29:43]
        prob=float(pred[2][1])
        alarm=row['tuned']['scene']['kind']=='obstacle'
        rows.append(dict(camera=c,prob=prob,attr=list(map(float,pred[2])),floor=int(region.sum()),box=box,
                         mask=[''.join(map(str,v)) for v in region],fallback=bool(row['fallback']),
                         alarm=alarm,evidence=evidence(prob,int(region.sum()),box,alarm),
                         items=[p for p in pred[0] if p['kind']!='person' and p['score']>=.30]))
        return row
    net.lane.one=inspect
    with patch.object(camera.f,'SOURCE',SOURCE):
        for i in choose(gpu):
            rows=[]
            images=camera.f.decode(pairs[i])
            net.eval(images)
            for item,(_,m),r in zip(rows,images,gpu[i]['views'],strict=True):
                require(item['camera']==m['camera']==r['camera'] and m['sha256']==r['sha256'],'JPEG')
                item.update(seq=m['sequence'],sha256=m['sha256'],pts=m['pts'],reference=r['full']['kind'],midpoint=i%200==100)
                table.append(item)
    with dest.open('x') as f:json.dump(dict(table=table,source=digest(Path(__file__)),lock=meta['frozen']),f,ensure_ascii=False,allow_nan=False,default=lambda x:x.item())
    print(len(table),'views',sum(r['alarm'] for r in table),'obstacle',flush=True)
if __name__=='__main__':run(Path(sys.argv[1]))
