"""Three consecutive high-similarity links. Shadow only, not a movement permission."""
from collections import deque
from pathlib import Path
import json,sys
from .texture_run import read,write,dump,digest,need,core,CAMS,TEST

def score(rows):
    hist=deque(maxlen=3)
    out=[]
    for r in rows:
        v=r['ncc']
        if r['status']=='ok' and int(r['support'])>=core.MIN_RICH and v not in ('',None) and float(v)>=core.MIN_NCC:
            hist.append(float(v))
        else:hist.clear()
        out.append(min(hist) if len(hist)==3 else None)
    return out

def limit(root):
    p=root/'D1/原片基线.csv'
    rows=read(p)
    thresholds={camera:max(v for v in score([r for r in rows if r['camera']==camera]) if v is not None)
                for camera in CAMS}
    return dict(thresholds=thresholds,fitted=digest(p),script=digest(Path(__file__)),plan=digest(TEST/'idle.md'))

def main(root,batch):
    cfg=limit(root)
    if batch=='D1':dump(root/'静态冻结.json',cfg)
    else:need(cfg==json.loads((root/'静态冻结.json').read_text()),'changed')
    d=root/batch
    raw=read(d/'原片基线.csv');events=read(d/'事件.csv');steps=read(d/'注入过程.csv')
    reference={c:[r for r in raw if r['camera']==c] for c in CAMS}
    flags=[]
    for ch in CAMS:
        for r,v in zip(reference[ch],score(reference[ch]),strict=True):
            alarm=v is not None and v>cfg['thresholds'][ch]
            flags.append(dict(camera=ch,seq=r['seq'],score=v,alarm=int(alarm)))
    write(d/'静态标记.csv',flags)
    need(len(steps)==5*len(events),'step count')
    combined=[]
    for i,e in enumerate(events):
        ch=e['camera']
        block=steps[5*i:5*i+5]
        need(all((r[k]==e[k]) for r in block for k in ('first','mode','camera','panel')),'binding')
        known=reference[ch]
        start=int(e['first'])-int(known[0]['seq'])
        priors=known[max(0,start-2):start]
        v=score(priors+block)[-5:]
        candidates=[j for j,n in enumerate(v) if n is not None and n>cfg['thresholds'][ch]]
        base=[j for j,r in enumerate(block) if r['cause']!='none']
        tick=min(candidates+base,default=None)
        hit=tick is not None
        row=known[start+tick] if hit else None
        combined.append(dict(first=e['first'],camera=ch,panel=e['panel'],mode=e['mode'],grade=e['group'],
            original=e['hit'],candidate=int(hit),first_tick=tick,
            age_ms=(int(row['host'])-int(known[start-1]['stamp']))/core.MS if hit else None,
            delay_ms=(int(row['host'])-int(known[start]['host']))/core.MS if hit else None))
    write(d/'静态补充.csv',combined)
    print(cfg['thresholds'],sum(r['alarm'] for r in flags))
    for k in ('transcode','partial'):
        sub=[r for r in combined if r['mode']==k and r['grade']=='still' and r['panel']=='fixed']
        print(batch,k,len(sub),sum(r['candidate'] for r in sub))
if __name__=='__main__':main(Path(sys.argv[1]),sys.argv[2])
